import cv2
import numpy as np

# Standard physical container dimensions in centimeters (cm) for scale only
STANDARD_CONTAINERS = {
    "salad_plate": {
        "type": "circular",
        "diameter_cm": 20.0,
        "name_ar": "صحن وسط / مقعر (20 سم)",
        "name_en": "Salad / Side Plate (20cm)"
    },
    "dinner_plate": {
        "type": "circular",
        "diameter_cm": 25.0,
        "name_ar": "صحن عشاء كبير (25 سم)",
        "name_en": "Dinner Plate (25cm)"
    },
    "round_bowl": {
        "type": "circular",
        "diameter_cm": 15.0,
        "name_ar": "زبدية شوربة / حبوب (15 سم)",
        "name_en": "Deep Bowl (15cm)"
    },
    "small_glass_bowl": {
        "type": "circular",
        "diameter_cm": 12.0,
        "name_ar": "كاسة / صحن صغير (12 سم)",
        "name_en": "Small Bowl (12cm)"
    },
    "flat_tray": {
        "type": "rectangular",
        "length_cm": 25.0,
        "width_cm": 18.0,
        "name_ar": "صينية / لوح مسطح",
        "name_en": "Flat Board / Tray"
    },
    "default_plate": {
        "type": "circular",
        "diameter_cm": 20.0,
        "name_ar": "صحن قياسي (20 سم)",
        "name_en": "Standard Plate (20cm)"
    }
}


def resolve_container_spec(container_type: str):
    """Resolves a container preset and flags whether a fallback preset was used."""
    if container_type in STANDARD_CONTAINERS:
        return container_type, STANDARD_CONTAINERS[container_type], False
    return "default_plate", STANDARD_CONTAINERS["default_plate"], True


def get_container_options(selected_type="salad_plate"):
    """Returns interactive container chip options for React Native Expo UI."""
    options = []
    for key, info in STANDARD_CONTAINERS.items():
        if key == "default_plate":
            continue
        options.append({
            "id": key,
            "name_ar": info["name_ar"],
            "name_en": info["name_en"],
            "diameter_cm": info.get("diameter_cm", info.get("length_cm")),
            "is_selected": (key == selected_type)
        })
    return options


def box_iou(box_a, box_b) -> float:
    """Computes IoU between two [x1, y1, x2, y2] bounding boxes."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def _xyxy_to_xywh(boxes):
    """Converts [x1, y1, x2, y2] boxes to OpenCV's required [x, y, w, h] format."""
    xywh = []
    for b in boxes:
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        xywh.append([x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)])
    return xywh


def fit_plane_ransac_svd(pts_valid, inlier_thresh=None, max_trials=100, seed=42):
    """
    Fits a 3D plane (n, d) with unit normal n (n[2] >= 0) satisfying n . p + d = 0.
    Uses a scale-invariant default RANSAC tolerance when inlier_thresh is None,
    followed by orthogonal least-squares SVD refinement on inliers.
    """
    pts = np.asarray(pts_valid, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 3:
        return None, None

    rng = np.random.default_rng(seed)
    if pts.shape[0] > 5000:
        idx = rng.choice(pts.shape[0], 5000, replace=False)
        pts = pts[idx]

    if inlier_thresh is None:
        median_z = float(np.median(pts[:, 2]))
        inlier_thresh = max(0.004, 0.015 * median_z)

    best_inliers = None
    best_count = 0
    n_pts = pts.shape[0]

    for _ in range(max_trials):
        sample_idx = rng.choice(n_pts, 3, replace=False)
        p1, p2, p3 = pts[sample_idx]
        n_cand = np.cross(p2 - p1, p3 - p1)
        norm_val = np.linalg.norm(n_cand)
        if norm_val < 1e-9:
            continue
        n_cand = n_cand / norm_val
        d_cand = -np.dot(n_cand, p1)
        dists = np.abs(pts @ n_cand + d_cand)
        inliers = dists < inlier_thresh
        count = int(np.sum(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers

    pts_fit = pts[best_inliers] if (best_inliers is not None and best_count >= 30) else pts

    mean_pt = np.mean(pts_fit, axis=0)
    centered = pts_fit - mean_pt
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    n = vh[2, :]
    if n[2] < 0:
        n = -n
    norm_n = np.linalg.norm(n)
    if norm_n < 1e-9:
        return None, None
    n = n / norm_n
    d = -float(np.dot(n, mean_pt))
    return (n, d), pts_fit


def detect_container_boxes(boxes, labels, scores, img_shape):
    """
    Separates container/plate boxes from food item boxes.
    Applies background filtering, area guard, and OpenCV NMS using [x, y, w, h].
    """
    container_keywords = ["plate", "bowl", "container", "dish", "tray", "box", "tupperware"]
    background_keywords = [
        "table", "counter", "desk", "background", "cloth", "floor",
        "napkin", "fork", "knife", "spoon", "cutting board"
    ]

    img_h, img_w = img_shape[:2]
    img_area = img_h * img_w

    food_boxes, food_labels, food_scores = [], [], []
    container_boxes, container_labels, container_scores = [], [], []

    for box, label, score in zip(boxes, labels, scores):
        lbl = label.lower().strip()

        # 1. Ignore empty or background labels
        if not lbl or any(bg in lbl for bg in background_keywords):
            continue

        # 2. Area guard: reject oversized detections covering > 55% of frame
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        if box_area > 0.55 * img_area:
            continue

        # 3. Classify container vs food
        is_container = any(kw in lbl for kw in container_keywords)
        if is_container:
            container_boxes.append(box)
            container_labels.append(label)
            container_scores.append(score)
        else:
            food_boxes.append(box)
            food_labels.append(label)
            food_scores.append(score)

    # 4. Apply NMS on food boxes (OpenCV expects [x, y, w, h], not [x1, y1, x2, y2])
    if len(food_boxes) > 1:
        indices = cv2.dnn.NMSBoxes(
            _xyxy_to_xywh(food_boxes),
            [float(s) for s in food_scores],
            score_threshold=0.20,
            nms_threshold=0.35
        )
        if len(indices) > 0:
            indices = np.array(indices).flatten()
            food_boxes = [food_boxes[i] for i in indices]
            food_labels = [food_labels[i] for i in indices]
            food_scores = [food_scores[i] for i in indices]

    # 5. Apply NMS and sort containers descending by area
    if len(container_boxes) > 1:
        c_indices = cv2.dnn.NMSBoxes(
            _xyxy_to_xywh(container_boxes),
            [float(s) for s in container_scores],
            score_threshold=0.20,
            nms_threshold=0.35
        )
        if len(c_indices) > 0:
            c_indices = np.array(c_indices).flatten()
            container_boxes = [container_boxes[i] for i in c_indices]
            container_labels = [container_labels[i] for i in c_indices]
            container_scores = [container_scores[i] for i in c_indices]

        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in container_boxes]
        sorted_indices = np.argsort(areas)[::-1]
        container_boxes = [container_boxes[i] for i in sorted_indices]
        container_labels = [container_labels[i] for i in sorted_indices]
        container_scores = [container_scores[i] for i in sorted_indices]

    return (
        np.array(food_boxes), food_labels, np.array(food_scores),
        np.array(container_boxes), container_labels, np.array(container_scores)
    )


def detect_plate_circle(img_bgr, food_boxes=None, food_masks=None):
    """Detects the circular rim of a round plate/bowl and returns (cx, cy, r_px) or None."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)

    fcx, fcy = w / 2.0, h / 2.0
    if food_boxes is not None and len(food_boxes) > 0:
        fcx = float((food_boxes[0][0] + food_boxes[0][2]) / 2.0)
        fcy = float((food_boxes[0][1] + food_boxes[0][3]) / 2.0)
    elif food_masks is not None and len(food_masks) > 0:
        all_food = np.zeros((h, w), dtype=bool)
        for fm in food_masks:
            all_food |= fm.astype(bool)
        if np.any(all_food):
            ys, xs = np.where(all_food)
            fcx, fcy = float(np.mean(xs)), float(np.mean(ys))

    min_r = int(min(h, w) * 0.22)
    max_r = int(max(h, w) * 0.48)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min_r,
        param1=50, param2=50, minRadius=min_r, maxRadius=max_r
    )
    if circles is None or len(circles) == 0:
        return None

    for c in circles[0]:
        cx, cy, r = float(c[0]), float(c[1]), float(c[2])
        if np.hypot(cx - fcx, cy - fcy) < (r * 0.45):
            return (cx, cy, r)

    c = circles[0][0]
    return (float(c[0]), float(c[1]), float(c[2]))


def estimate_plate_contour_fallback(img_bgr, food_masks=None, food_boxes=None):
    """
    Robust plate detector that first searches for circular plates via HoughCircles
    enclosing the food items, and falls back to contour analysis with aspect ratio guards.
    """
    h, w = img_bgr.shape[:2]
    img_area = h * w

    circle = detect_plate_circle(img_bgr, food_boxes=food_boxes, food_masks=food_masks)
    if circle is not None:
        cx, cy, r = circle
        x1 = max(0.0, float(cx - r))
        y1 = max(0.0, float(cy - r))
        x2 = min(float(w), float(cx + r))
        y2 = min(float(h), float(cy + r))
        return np.array([x1, y1, x2, y2], dtype=np.float32)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)
    edges = cv2.Canny(blurred, 30, 100)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(edges_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    best_cnt = None
    max_area = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if (0.15 * img_area) < area < (0.70 * img_area):
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = min(bw, bh) / max(bw, bh)
            if aspect > 0.60 and area > max_area:
                max_area = area
                best_cnt = cnt

    if best_cnt is not None:
        x, y, bw, bh = cv2.boundingRect(best_cnt)
        return np.array([x, y, x + bw, y + bh], dtype=np.float32)
    return None


def _ray_plane_point(u, v, fx, fy, cx, cy, n, d):
    """Intersects pinhole pixel ray (u, v) with plane n . p + d = 0 (meters)."""
    ray = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
    denom = float(np.dot(ray, n))
    if denom <= 0.01:
        return None
    t = -d / denom
    if t <= 0.01:
        return None
    return t * ray


def _estimate_ellipse_diameter_in_plane(pcx, pcy, rx, ry, img_shape, fx, fy, cx, cy, n, d, num_samples=72):
    """
    Intersects sampled contour rays of a 2D circular/elliptical rim with the fitted
    3D rim plane and measures the unbiased in-plane diameter (cm) from opposite chords.
    """
    h_max, w_max = img_shape[:2]
    thetas = np.linspace(0.0, 2.0 * np.pi, num_samples, endpoint=False)
    pts_3d = [None] * num_samples
    for idx, th in enumerate(thetas):
        u = pcx + rx * np.cos(th)
        v = pcy + ry * np.sin(th)
        if 0.0 <= u <= (w_max - 1.0) and 0.0 <= v <= (h_max - 1.0):
            pts_3d[idx] = _ray_plane_point(u, v, fx, fy, cx, cy, n, d)

    half = num_samples // 2
    chords_cm = []
    for i in range(half):
        p_a = pts_3d[i]
        p_b = pts_3d[i + half]
        if p_a is not None and p_b is not None:
            chords_cm.append(float(np.linalg.norm(p_a - p_b)) * 100.0)

    if len(chords_cm) >= 12:
        return float(np.median(chords_cm))

    valid_pts = np.array([p for p in pts_3d if p is not None], dtype=np.float64)
    if valid_pts.shape[0] >= 12:
        center = valid_pts.mean(axis=0)
        radii = np.linalg.norm(valid_pts - center, axis=1)
        return float(np.median(radii) * 2.0 * 100.0)
    return None


def compute_container_scale(
    container_box,
    points3d,
    container_type="salad_plate",
    plate_circle=None,
    food_masks=None,
    fx=None,
    fy=None,
    cx=None,
    cy=None,
    diameter_cm=None
):
    """
    Calculates the 3D physical scale factor s = D_known / D_estimated by fitting
    the container rim plane in 3D and measuring the unbiased in-plane span (avoiding
    camera-frame tilt foreshortening and Q98-Q2 bounding-box shrinkage).
    Supports both circular containers (diameter_cm) and rectangular trays (length_cm).
    """
    resolved_type, target_info, fallback_used = resolve_container_spec(container_type)
    c_shape = target_info.get("type", "circular")
    if diameter_cm is not None:
        if c_shape != "circular" or not np.isfinite(diameter_cm) or diameter_cm <= 0:
            raise ValueError("Expected a positive diameter for a circular dish")
        target_info = dict(target_info, diameter_cm=float(diameter_cm))
    known_span_cm = float(
        target_info["length_cm"] if c_shape == "rectangular" else target_info["diameter_cm"]
    )

    base_info = {
        "container_type": container_type,
        "resolved_container_type": resolved_type,
        "fallback_container_used": fallback_used,
        "known_diameter_cm": known_span_cm,
    }

    h_max, w_max = points3d.shape[:2]
    x1, y1, x2, y2 = container_box.astype(int)
    x1 = max(0, min(x1, w_max - 1))
    x2 = max(0, min(x2, w_max))
    y1 = max(0, min(y1, h_max - 1))
    y2 = max(0, min(y2, h_max))

    # Build camera-center intrinsics fallback if not passed explicitly
    if cx is None:
        cx = w_max / 2.0
    if cy is None:
        cy = h_max / 2.0
    can_raycast = (fx is not None and fy is not None and fx > 0 and fy > 0)

    # Determine container ellipse geometry in image space
    if c_shape == "circular" and plate_circle is not None:
        pcx, pcy, pr = float(plate_circle[0]), float(plate_circle[1]), float(plate_circle[2])
        rx_img, ry_img = pr, pr
        rim_source = "hough_rim_plane"
    else:
        pcx = 0.5 * (x1 + x2)
        pcy = 0.5 * (y1 + y2)
        rx_img = max(1.0, 0.5 * (x2 - x1))
        ry_img = max(1.0, 0.5 * (y2 - y1))
        rim_source = "box_ellipse_rim_plane" if c_shape == "circular" else "rect_in_plane_pca"

    uu, vv = np.meshgrid(np.arange(w_max), np.arange(h_max))
    valid_depth = ~np.isnan(points3d).any(axis=-1) & np.isfinite(points3d).all(axis=-1) & (points3d[:, :, 2] > 0.05)

    food_union = np.zeros((h_max, w_max), dtype=bool)
    if food_masks is not None and len(food_masks) > 0:
        for fm in food_masks:
            food_union |= fm.astype(bool)

    estimated_span_cm = None
    method = rim_source

    if c_shape == "circular":
        norm_rad = np.sqrt(((uu - pcx) / rx_img) ** 2 + ((vv - pcy) / ry_img) ** 2)
        rim_mask = (norm_rad >= 0.90) & (norm_rad <= 1.03) & valid_depth & (~food_union)
        if int(np.sum(rim_mask)) < 80:
            rim_mask = (norm_rad >= 0.82) & (norm_rad <= 1.05) & valid_depth & (~food_union)
        if int(np.sum(rim_mask)) < 80:
            rim_mask = (norm_rad <= 1.0) & valid_depth & (~food_union)
        if int(np.sum(rim_mask)) < 80:
            rim_mask = (norm_rad <= 1.0) & valid_depth

        pts_rim = points3d[rim_mask]
        if pts_rim.shape[0] < 50:
            return 1.0, {**base_info, "status": "insufficient_points"}

        plane, pts_inliers = fit_plane_ransac_svd(pts_rim)
        if plane is None:
            return 1.0, {**base_info, "status": "plane_fit_failed"}
        n, d = plane

        if can_raycast:
            estimated_span_cm = _estimate_ellipse_diameter_in_plane(
                pcx, pcy, rx_img, ry_img, (h_max, w_max), fx, fy, cx, cy, n, d
            )
        if estimated_span_cm is None:
            # Fallback: project rim inliers into their plane and measure unbiased radial span
            center = pts_inliers.mean(axis=0)
            in_plane = pts_inliers - center
            in_plane = in_plane - np.outer(in_plane @ n, n)
            radii = np.linalg.norm(in_plane, axis=1)
            estimated_span_cm = float(np.percentile(radii, 99) * 2.0 * 100.0)
            method = f"{rim_source}_inlier_fallback"
    else:
        # Rectangular tray: fit 3D plane and measure unbiased in-plane PCA major span
        box_mask = np.zeros((h_max, w_max), dtype=bool)
        box_mask[y1:y2, x1:x2] = True
        tray_mask = box_mask & valid_depth & (~food_union)
        if int(np.sum(tray_mask)) < 100:
            tray_mask = box_mask & valid_depth

        pts_tray = points3d[tray_mask]
        if pts_tray.shape[0] < 100:
            return 1.0, {**base_info, "status": "insufficient_points"}

        plane, pts_inliers = fit_plane_ransac_svd(pts_tray)
        if plane is None:
            return 1.0, {**base_info, "status": "plane_fit_failed"}
        n, d = plane

        # Project all valid box points (including food footprints) onto the tray plane
        # so food masking cannot leave a hole that shrinks the tray span.
        all_box_pts = points3d[box_mask & valid_depth]
        if all_box_pts.shape[0] < 100:
            all_box_pts = pts_inliers
        center = pts_inliers.mean(axis=0)
        rel = all_box_pts - center
        in_plane = rel - np.outer(rel @ n, n)
        _, _, vh = np.linalg.svd(in_plane, full_matrices=False)
        coords_1 = in_plane @ vh[0, :]
        # Correct uniform [0, L] trimming factor for Q99 - Q1 = 0.98 * L
        span_major_cm = float((np.percentile(coords_1, 99) - np.percentile(coords_1, 1)) / 0.98) * 100.0
        estimated_span_cm = span_major_cm

    if estimated_span_cm is None or estimated_span_cm <= 1.0:
        return 1.0, {
            **base_info,
            "status": "invalid_span",
            "estimated_diameter_cm": round(float(estimated_span_cm or 0.0), 1),
            "method": method
        }

    scale_factor = known_span_cm / estimated_span_cm
    if not np.isfinite(scale_factor) or not 0.15 <= scale_factor <= 2.0:
        return 1.0, {**base_info, "status": "scale_out_of_range",
                     "estimated_diameter_cm": round(estimated_span_cm, 2),
                     "method": method}
    if fallback_used:
        return 1.0, {**base_info, "status": "unknown_container"}

    return scale_factor, {
        **base_info,
        "status": "success",
        "method": method,
        "estimated_diameter_cm": round(estimated_span_cm, 1),
        "scale_factor": round(scale_factor, 4)
    }


def apply_scale_calibration(depth_map, points3d, scale_factor):
    """
    Applies the uniform metric scale calibration factor s:
    Z_calibrated = Z * s, X_calibrated = X * s, Y_calibrated = Y * s.
    """
    calibrated_depth = depth_map * scale_factor
    calibrated_points3d = points3d * scale_factor
    return calibrated_depth, calibrated_points3d
