import math
import os
os.environ["PYTORCH_NVFUSER_DISABLE"] = "1"
os.environ["PYTORCH_JIT_DISABLE"] = "1"
import cv2
import numpy as np
import torch
import json
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, Annotated
import reference_plate
from analysis_events import emit
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from PIL import Image, ImageOps
from PIL.ExifTags import TAGS
import io
import time
import base64

from usda_client import calculate_macros, get_food_density
from container_calibrator import (
    detect_container_boxes,
    detect_plate_circle,
    estimate_plate_contour_fallback,
    compute_container_scale,
    apply_scale_calibration,
    get_container_options,
    resolve_container_spec,
    box_iou
)
from volume_integrator import (
    fit_global_container_plane,
    calculate_volumetric_weight,
    estimate_cavity
)

app = FastAPI(
    title="NutriLens AI - 3D Food Weight & Macro Detection Pipeline",
    description="Local 3D computer vision API for estimating food weight and macronutrients from a food photo and an optional empty plate reference.",
    version="1.0.0"
)

# Enable CORS for React Native Expo mobile frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAM2_CHECKPOINT = os.environ.get(
    "SAM2_CHECKPOINT",
    "/mnt/d/NutriLens_Backend/sam2.1_hiera_large.pt" if os.path.exists("/mnt/d/NutriLens_Backend/sam2.1_hiera_large.pt")
    else ("sam2.1_hiera_large.pt" if os.path.exists("sam2.1_hiera_large.pt") else "./checkpoints/sam2.1_hiera_large.pt")
)
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
DINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"

BOX_THRESHOLD = 0.25

# Global models cache dictionary
models = {}


def get_models(paired=False):
    """Lazy model loader ensuring models are initialized once and cached."""
    if "dino" not in models:
        print("Loading Grounding DINO on CPU...")
        models["dino_proc"] = AutoProcessor.from_pretrained(DINO_MODEL_ID)
        models["dino"] = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_MODEL_ID).to("cpu")
    if "sam2" not in models:
        if not os.path.exists(SAM2_CHECKPOINT):
            raise FileNotFoundError(
                f"SAM 2.1 checkpoint not found at '{SAM2_CHECKPOINT}'. "
                "Download sam2.1_hiera_large.pt into ./checkpoints/ or set SAM2_CHECKPOINT."
            )
        print(f"Loading SAM 2.1 from {SAM2_CHECKPOINT} on {DEVICE}...")
        sam2_model = build_sam2(SAM2_CONFIG, SAM2_CHECKPOINT, device=DEVICE, apply_postprocessing=False)
        models["sam2"] = SAM2ImagePredictor(sam2_model)
    if paired:
        if "dav2" not in models:
            models["dav2"] = reference_plate.load_depth(DEVICE)
    elif "metric3d" not in models:
        print(f"Loading Metric3D ViT-Large on {DEVICE}...")
        local_repo = os.getenv("METRIC3D_REPO")
        depth_model = torch.hub.load(local_repo or "yvanyin/metric3d", "metric3d_vit_large",
                                     source="local" if local_repo else "github", pretrain=True)
        models["metric3d"] = depth_model.to(DEVICE).eval()
    return models


def predict_depth(image_rgb, fx, fy, cx, cy, m):
    """Return axial depth in metres on the original pixel grid."""
    H_orig, W_orig = image_rgb.shape[:2]
    intrinsic = [fx, fy, cx, cy]

    input_size = (616, 1064)
    scale = min(input_size[0] / H_orig, input_size[1] / W_orig)
    new_w = max(1, int(round(W_orig * scale)))
    new_h = max(1, int(round(H_orig * scale)))
    rgb_resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    scale_x = new_w / W_orig
    scale_y = new_h / H_orig
    intrinsic_scaled = [intrinsic[0] * scale_x, intrinsic[1] * scale_y, intrinsic[2] * scale_x, intrinsic[3] * scale_y]

    padding = [123.675, 116.28, 103.53]
    h_s, w_s = rgb_resized.shape[:2]
    pad_h = input_size[0] - h_s
    pad_w = input_size[1] - w_s
    pad_h_half = pad_h // 2
    pad_w_half = pad_w // 2
    rgb_padded = cv2.copyMakeBorder(
        rgb_resized, pad_h_half, pad_h - pad_h_half, pad_w_half, pad_w - pad_w_half,
        cv2.BORDER_CONSTANT, value=padding
    )
    pad_info = [pad_h_half, pad_h - pad_h_half, pad_w_half, pad_w - pad_w_half]

    mean = torch.tensor([123.675, 116.28, 103.53]).float()[:, None, None]
    std = torch.tensor([58.395, 57.12, 57.375]).float()[:, None, None]
    rgb_tensor = torch.from_numpy(rgb_padded.transpose((2, 0, 1))).float()
    rgb_tensor = torch.div((rgb_tensor - mean), std)[None, :, :, :].to(DEVICE)

    with torch.no_grad():
        pred_depth, _, _ = m["metric3d"].inference({"input": rgb_tensor})

    pred_depth = pred_depth.squeeze()
    pred_depth = pred_depth[pad_info[0]: pred_depth.shape[0] - pad_info[1], pad_info[2]: pred_depth.shape[1] - pad_info[3]]
    pred_depth = torch.nn.functional.interpolate(pred_depth[None, None, :, :], (H_orig, W_orig), mode="bilinear").squeeze()

    # Official Metric3D canonical de-normalization + valid-range clamping
    canonical_to_real_scale = intrinsic_scaled[0] / 1000.0
    pred_depth = torch.clamp(pred_depth, min=0.0, max=300.0)
    depth_map_metres = np.nan_to_num(
        (pred_depth * canonical_to_real_scale).cpu().numpy(),
        nan=0.0, posinf=0.0, neginf=0.0
    )
    return depth_map_metres


def get_camera_intrinsics(image_pil, resized_width, resized_height=None, focal_override=None):
    """Extract 35mm equivalent focal length from EXIF or fallback to standard phone lens (23mm)."""
    if focal_override and focal_override > 0:
        focal_length_35mm = float(focal_override)
    else:
        exif_data = image_pil._getexif() if hasattr(image_pil, "_getexif") else None
        focal_length_35mm = None
        if exif_data:
            for tag, value in exif_data.items():
                tag_name = TAGS.get(tag, tag)
                if tag_name == "FocalLengthIn35mmFilm":
                    focal_length_35mm = float(value)
                    break
        if focal_length_35mm is None:
            focal_length_35mm = 23.0  # Standard modern smartphone wide camera equivalent
    if resized_height is None:
        if hasattr(image_pil, "size"):
            _, resized_height = image_pil.size
        else:
            resized_height = resized_width
    # Match the diagonal angle of view of a 36 mm by 24 mm reference frame (CIPA DCG-X002-2015).
    f_pixel = focal_length_35mm * math.hypot(resized_width, resized_height) / math.hypot(36.0, 24.0)
    return f_pixel, f_pixel


def backproject_pixels(depth_map, fx, fy, cx, cy):
    """Backprojects depth map pixels into camera frame 3D point cloud [X, Y, Z]."""
    h, w = depth_map.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    Z = depth_map
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    return np.stack([X, Y, Z], axis=-1)


@app.get("/health")
def health_check():
    """Health check endpoint to verify backend status and GPU availability."""
    return {
        "status": "online",
        "device": DEVICE,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "models_loaded": list(models.keys()),
        "sam2_checkpoint_found": os.path.exists(SAM2_CHECKPOINT)
    }


@app.post("/analyze-image")
async def analyze_image(
    file: UploadFile = File(...),
    ingredients: Optional[str] = Form(None),
    container_type: Optional[str] = Form("salad_plate"),
    focal_length_35mm: Optional[float] = Form(None),
    diameter_cm: Optional[float] = Form(None),
    bulk_density_g_cm3: Optional[float] = Form(None),
    empty_plate: Annotated[Optional[UploadFile], File()] = None
):
    """
    Analyzes an uploaded food photo using NutriLens 3D AI pipeline.
    Estimates 3D depth, performs rim-plane container scale calibration,
    computes frustum + radial power-law cavity volume and mass using
    as-served bulk density, queries USDA FoodData Central, and returns
    nutrition breakdown plus annotated overlay.
    """
    start_time = time.time()

    resolved_ctype, c_spec, c_fallback_used = resolve_container_spec(container_type)
    if c_fallback_used or (diameter_cm is not None and c_spec["type"] != "circular"):
        return JSONResponse(status_code=422, content={"status": "invalid_container"})
    for name, value in (("diameter_cm", diameter_cm), ("focal_length_35mm", focal_length_35mm),
                        ("bulk_density_g_cm3", bulk_density_g_cm3)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            return JSONResponse(status_code=422, content={"status": "invalid_" + name})

    # 1. Read and parse image (extract EXIF before exif_transpose)
    try:
        contents = await file.read()
        raw_pil = Image.open(io.BytesIO(contents))
        exif_focal_35mm = None
        exif_data = raw_pil._getexif() if hasattr(raw_pil, "_getexif") else None
        if exif_data:
            for tag, value in exif_data.items():
                if TAGS.get(tag, tag) == "FocalLengthIn35mmFilm":
                    exif_focal_35mm = float(value)
                    break
        image_pil = ImageOps.exif_transpose(raw_pil).convert("RGB")
    except Exception as e:
        return JSONResponse(status_code=400, content={"status": "error", "message": f"Invalid image file: {e}"})

    if empty_plate is not None:
        if c_spec["type"] != "circular":
            return JSONResponse(status_code=422, content={"status":"reference_requires_circular_plate"})
        try:
            reference = Image.open(io.BytesIO(await empty_plate.read()))
            ref_exif = (reference._getexif() or {}).get(41989) if hasattr(reference, "_getexif") else None
            ref_focal = focal_length_35mm or float(ref_exif or 23.)
            ref_rgb = np.array(ImageOps.exif_transpose(reference).convert("RGB"))
        except (OSError, ValueError, TypeError):
            return JSONResponse(status_code=400, content={"status":"invalid_empty_plate"})

    W_orig, H_orig = image_pil.size
    image_rgb = np.array(image_pil)

    # 2. Formulate dynamic DINO prompt
    candidate_items = []
    if ingredients:
        try:
            parsed = json.loads(ingredients)
            if isinstance(parsed, list):
                candidate_items = [str(x).strip() for x in parsed if str(x).strip()]
            elif isinstance(parsed, str):
                candidate_items = [str(x).strip() for x in parsed.split(",") if str(x).strip()]
        except Exception:
            candidate_items = [str(x).strip() for x in ingredients.split(",") if str(x).strip()]

    if not candidate_items and os.path.exists("recipe.json"):
        try:
            with open("recipe.json", "r", encoding="utf-8") as f:
                r_data = json.load(f)
            if isinstance(r_data, dict) and "ingredients" in r_data:
                candidate_items = [str(x).strip() for x in r_data["ingredients"] if str(x).strip()]
            elif isinstance(r_data, list):
                candidate_items = [str(x).strip() for x in r_data if str(x).strip()]
        except Exception:
            pass

    if candidate_items:
        dino_prompt = " . ".join(candidate_items) + " . plate . bowl . container ."
    else:
        dino_prompt = "chicken . meat . rice . broccoli . french fries . pasta . salad . potatoes . plate . bowl . container ."

    # 3. Load models
    m = get_models(paired=empty_plate is not None)

    emit("detecting", image_rgb, dino_prompt)
    # 4. Run Grounding DINO detection (on CPU)
    inputs = m["dino_proc"](images=image_pil, text=dino_prompt, return_tensors="pt").to("cpu")
    with torch.no_grad():
        dino_outputs = m["dino"](**inputs)

    dino_results = m["dino_proc"].post_process_grounded_object_detection(
        dino_outputs, inputs.input_ids, threshold=BOX_THRESHOLD, target_sizes=[(H_orig, W_orig)]
    )[0]

    raw_boxes = dino_results["boxes"].cpu().numpy()
    raw_scores = dino_results["scores"].cpu().numpy()
    raw_labels = dino_results["text_labels"]

    food_boxes, food_labels, food_scores, container_boxes, container_labels, container_scores = detect_container_boxes(
        raw_boxes, raw_labels, raw_scores, (H_orig, W_orig)
    )

    emit("boxes", image_rgb, raw_boxes, raw_labels, raw_scores)
    # Fallback container detection if DINO missed it or detected oversized box (table/room)
    img_area = H_orig * W_orig
    valid_cboxes, valid_clabels = [], []
    for cb, cl in zip(container_boxes, container_labels):
        cb_area = (cb[2] - cb[0]) * (cb[3] - cb[1])
        if cb_area < 0.70 * img_area:
            valid_cboxes.append(cb)
            valid_clabels.append(cl)

    if len(valid_cboxes) == 0:
        fallback_cbox = estimate_plate_contour_fallback(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), food_boxes=food_boxes)
        if fallback_cbox is not None:
            container_boxes = np.array([fallback_cbox])
            container_labels = ["plate"]
        else:
            container_boxes = np.array([])
            container_labels = []
    else:
        container_boxes = np.array(valid_cboxes)
        container_labels = valid_clabels

    if len(food_boxes) == 0:
        return {
            "status": "no_food_detected",
            "message": "No food items detected in the image.",
            "prompt_used": dino_prompt,
            "container_found": len(container_boxes) > 0
        }

    if bulk_density_g_cm3 is not None and len(food_boxes) != 1:
        return JSONResponse(status_code=422, content={"status": "density_requires_one_item"})
    # 5. Run SAM 2.1 Full-Box Segmentation
    m["sam2"].set_image(image_rgb)
    masks, _, _ = m["sam2"].predict(box=food_boxes, multimask_output=False)
    if masks.ndim == 4:
        food_masks = (masks[:, 0, :, :] > 0.0)
    elif masks.ndim == 3:
        food_masks = (masks > 0.0)
    else:
        food_masks = np.array([masks > 0.0])

    emit("masks", image_rgb, food_masks, food_labels)
    overlay_masks = food_masks
    if empty_plate is not None:
        diameter = float(diameter_cm or c_spec["diameter_cm"])
        container_radius_cm = diameter / 2
        focal = focal_length_35mm or exif_focal_35mm or 23.
        stage = "empty_plate"
        try:
            depth, sectors, ref_stats = reference_plate.surface(
                ref_rgb, [], diameter, ref_focal, m["dav2"])
            stage = "full_plate"
            depth_map_calib, food_masks, container_base_plane, plane_info, fx, full_stats = (
                reference_plate.surface(image_rgb, food_masks, diameter, focal, m["dav2"]))
        except reference_plate.GeometryError as exc:
            return {"status": "calibration_failed", "image": stage, "reason": str(exc)}
        fy = fx
        cy, cx = (size / 2 for size in depth_map_calib.shape)
        calib_meta = dict(method="empty_plate_profile", depth_model="dav2_metric_indoor_large",
            container_detected=True, container_type=container_type, calib_status="success",
            known_container_cm=diameter, diameter_source="input" if diameter_cm else "preset",
            focal_length_35mm=focal, cavity_depth_cm=depth, cavity_source="empty_plate",
            visible_sectors=sectors, plane_source="rim_annulus", empty=ref_stats, full=full_stats)
    else:
        # 6. Run Metric3D ViT-Large Metric Depth Estimation
        effective_focal_override = focal_length_35mm if (focal_length_35mm and focal_length_35mm > 0) else exif_focal_35mm
        fx, fy = get_camera_intrinsics(image_pil, W_orig, H_orig, focal_override=effective_focal_override)
        cx = W_orig / 2.0
        cy = H_orig / 2.0
        depth_map_metres = predict_depth(image_rgb, fx, fy, cx, cy, m)

        # 7. Container-Based Scale Auto-Calibration
        points3d = backproject_pixels(depth_map_metres, fx, fy, cx, cy)
        scale_factor = 1.0
        valid_global = depth_map_metres[np.isfinite(depth_map_metres) & (depth_map_metres > 0.05)]
        calib_meta = {
            "container_detected": False,
            "container_type": container_type,
            "resolved_container_type": resolved_ctype,
            "fallback_container_used": c_fallback_used,
            "scale_factor": 1.0,
            "focal_length_35mm": effective_focal_override or 23.0,
            "focal_source": "input" if focal_length_35mm else ("exif" if exif_focal_35mm else "default"),
            "diameter_source": "input" if diameter_cm else "preset",
            "camera_distance_cm": round(float(np.median(valid_global) * 100.0), 1) if valid_global.size > 0 else 0.0
        }

        # Detect circular rim for circular containers only, and verify alignment with container_box
        plate_circle = None
        if c_spec.get("type", "circular") == "circular":
            cand_circle = detect_plate_circle(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), food_boxes=food_boxes)
            if cand_circle is not None:
                if len(container_boxes) > 0:
                    ccx, ccy, cr = cand_circle
                    circle_box = [
                        max(0.0, ccx - cr), max(0.0, ccy - cr),
                        min(float(W_orig), ccx + cr), min(float(H_orig), ccy + cr)
                    ]
                    if box_iou(circle_box, container_boxes[0]) >= 0.50:
                        plate_circle = cand_circle
                else:
                    plate_circle = cand_circle

        if len(container_boxes) == 0 and plate_circle is not None:
            x, y, r = plate_circle
            container_boxes = np.array([[x-r, y-r, x+r, y+r]])
        if len(container_boxes) > 0:
            cbox = container_boxes[0]
            scale_factor, calib_info = compute_container_scale(
                cbox, points3d, container_type,
                plate_circle=plate_circle, food_masks=food_masks,
                fx=fx, fy=fy, cx=cx, cy=cy, diameter_cm=diameter_cm
            )
            if calib_info["status"] != "success":
                return {"status": "calibration_failed", "calibration": calib_info}
            depth_map_calib, points3d = apply_scale_calibration(depth_map_metres, points3d, scale_factor)
            calib_meta["container_detected"] = (calib_info.get("status") == "success")
            calib_meta["scale_factor"] = round(float(scale_factor), 4)
            calib_meta["calib_method"] = calib_info.get("method")
            calib_meta["calib_status"] = calib_info.get("status")
            calib_meta["estimated_container_cm"] = calib_info.get("estimated_diameter_cm")
            calib_meta["known_container_cm"] = calib_info.get("known_diameter_cm")

            cx1, cy1, cx2, cy2 = np.clip(cbox.astype(int), [0, 0, 0, 0], [W_orig - 1, H_orig - 1, W_orig, H_orig])
            c_depths = depth_map_calib[cy1:cy2, cx1:cx2]
            valid_cd = c_depths[np.isfinite(c_depths) & (c_depths > 0.01)]
            if valid_cd.size > 0:
                calib_meta["camera_distance_cm"] = round(float(np.median(valid_cd) * 100.0), 1)
        else:
            return {"status": "calibration_failed", "reason": "no_container"}

        emit("depth", "full", depth_map_calib)
        # 8. Fit global container rim plane
        cbox = container_boxes[0] if len(container_boxes) > 0 else None
        container_base_plane, plane_info = fit_global_container_plane(
            cbox, points3d, food_masks, plate_circle=plate_circle, return_info=True
        )
        calib_meta["plane_source"] = plane_info.get("plane_source", "none")

        known_d_cm = calib_meta.get("known_container_cm")
        container_radius_cm = (
            float(known_d_cm) / 2.0
            if (c_spec.get("type", "circular") == "circular" and known_d_cm)
            else None
        )

        depth, source, sectors = estimate_cavity(
            points3d, food_masks, container_base_plane, plane_info, container_radius_cm)
        if container_radius_cm is None:
            depth, source = 0., "flat_tray"
        calib_meta.update(cavity_depth_cm=depth, cavity_source=source, visible_sectors=sectors)
        if container_base_plane is None or (container_radius_cm and plane_info["plane_source"] != "rim_annulus"):
            return {"status": "insufficient_geometry", "calibration": calib_meta}

        calib_meta["method"] = "single_image_metric3d"

    emit("integrating")
    # 9. Volume, As-Served Bulk Density & USDA Nutrition Calculation
    items_result = []
    items_mask_indices = []
    total_weight = 0.0
    total_cal = 0.0
    total_p = 0.0
    total_c = 0.0
    total_f = 0.0

    for i, mask in enumerate(food_masks):
        lbl = food_labels[i]
        vol_res = calculate_volumetric_weight(
            mask_bool=mask,
            depth_map_calibrated=depth_map_calib,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            label=lbl,
            base_plane=container_base_plane,
            cavity_depth_cm=depth, bulk_density=bulk_density_g_cm3,
            container_radius_cm=container_radius_cm,
            rim_center_3d=plane_info.get("rim_center_3d"),
            plane_source=plane_info.get("plane_source", "unknown")
        )
        if not vol_res or vol_res["weight_g_raw"] <= 0 or vol_res["plane_source"] == "percentile_fallback":
            return {"status": "insufficient_geometry", "calibration": calib_meta}
        if vol_res is not None:
            m_nutr = vol_res["macros"]
            box_coords = [int(v) for v in food_boxes[i]]
            item_entry = {
                "label": lbl,
                "weight_g": vol_res["weight_g"],
                "volume_above_cm3": vol_res["volume_above_cm3"],
                "cavity_volume_cm3": vol_res["cavity_volume_cm3"],
                "contact_area_cm2": vol_res["contact_area_cm2"],
                "cavity_applied": vol_res["cavity_applied"],
                "median_surface_above_rim_cm": vol_res["median_surface_above_rim_cm"],
                "below_floor_fraction": vol_res["below_floor_fraction"],
                "cavity_skip_reason": vol_res["cavity_skip_reason"],
                "plane_source": vol_res["plane_source"],
                "bulk_volume_cm3": vol_res["bulk_volume_cm3"],
                "net_volume_cm3": vol_res["net_volume_cm3"],
                "density_g_cm3": round(vol_res["density_g_cm3"], 3),
                "density_source": "input" if bulk_density_g_cm3 else "table",
                "density_basis": vol_res["density_basis"],
                "porosity": vol_res["porosity"],
                "reference_porosity": vol_res["reference_porosity"],
                "box": box_coords,
                "macros": {
                    "calories": round(m_nutr["calories"], 1),
                    "protein_g": round(m_nutr["protein_g"], 1),
                    "carbs_g": round(m_nutr["carbs_g"], 1),
                    "fat_g": round(m_nutr["fat_g"], 1),
                    "source": m_nutr.get("source", "USDA FoodData Central"),
                    "matched_desc": m_nutr.get("matched_desc", lbl)
                }
            }
            items_result.append(item_entry)
            items_mask_indices.append(i)
            total_weight += vol_res["weight_g_raw"]
            total_cal += m_nutr["calories"]
            total_p += m_nutr["protein_g"]
            total_c += m_nutr["carbs_g"]
            total_f += m_nutr["fat_g"]

    # A majority of surface points behind the estimated dish floor is inconsistent.
    status = "success" if depth is not None else "above_rim_only"
    if any((item["below_floor_fraction"] or 0) > 0.5 for item in items_result):
        status = "inconsistent_geometry"

    # 10. Generate Visual Annotation Overlay
    annotated_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    palette = [
        (0, 165, 255),   # Orange
        (50, 205, 50),   # Lime Green
        (238, 130, 238), # Violet
        (0, 215, 255),   # Gold
        (255, 144, 30),  # Dodger Blue
    ]

    for mask_idx, item in zip(items_mask_indices, items_result):
        mask = overlay_masks[mask_idx]
        col = palette[mask_idx % len(palette)]

        # Semi-transparent mask overlay
        annotated_bgr[mask] = (annotated_bgr[mask] * 0.55 + np.array(col) * 0.45).astype(np.uint8)

        # Box & Badge
        bx1, by1, bx2, by2 = item["box"]
        cv2.rectangle(annotated_bgr, (bx1, by1), (bx2, by2), col, 2)

        badge_text = f"{item['label'].title()}: {item['weight_g']:.0f}g | {item['macros']['calories']:.0f} kcal"
        if status != "success":
            badge_text = status
        (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(annotated_bgr, (bx1, max(0, by1 - 24)), (bx1 + tw + 10, by1), col, -1)
        cv2.putText(annotated_bgr, badge_text, (bx1 + 5, max(16, by1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    if len(container_boxes) > 0:
        cbx1, cby1, cbx2, cby2 = container_boxes[0].astype(int)
        cv2.rectangle(annotated_bgr, (cbx1, cby1), (cbx2, cby2), (255, 255, 255), 1, cv2.LINE_AA)
        known_ref = calib_meta.get("known_container_cm")
        ref_text = f"Container Ref: {known_ref}cm" if known_ref is not None else "Container Ref: uncalibrated"
        cv2.putText(annotated_bgr, ref_text, (cbx1 + 5, cby2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    # Save output image
    out_filename = f"nutrilens_result_{time.time_ns()}.jpg"
    cv2.imwrite(out_filename, annotated_bgr)

    # Base64 encode for direct rendering in React Native Expo Image component
    _, buffer = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    annotated_b64 = base64.b64encode(buffer).decode("utf-8")

    elapsed = round(time.time() - start_time, 2)

    return {
        "status": status,
        "elapsed_seconds": elapsed,
        "total_meal": {
            "weight_g": round(total_weight, 1),
            "calories": round(total_cal, 1),
            "protein_g": round(total_p, 1),
            "carbs_g": round(total_c, 1),
            "fat_g": round(total_f, 1)
        },
        "items": items_result,
        "calibration": calib_meta,
        "container_options": get_container_options(selected_type=container_type),
        "annotated_image_path": out_filename,
        "annotated_image_base64": annotated_b64
    }
