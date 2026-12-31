import re
import numpy as np
from usda_client import calculate_macros, get_food_density
from container_calibrator import fit_plane_ransac_svd

# Reference/informational inter-granular packing void-fraction table Phi.
# IMPORTANT: Because FOOD_DENSITY_TABLE now stores as-served BULK densities
# (voids already included per USDA SR Legacy / FAO INFOODS v2.0), Phi is NOT
# applied a second time during mass calculation (no double-counting).
FOOD_POROSITY_TABLE = {
    "french fries": 0.40,
    "fries": 0.40,
    "broccoli": 0.45,
    "steamed broccoli": 0.45,
    "chicken": 0.12,
    "cooked chicken": 0.12,
    "shredded cooked chicken": 0.15,
    "grilled chicken": 0.10,
    "rice": 0.18,
    "cooked rice": 0.18,
    "green beans": 0.35,
    "chickpeas": 0.25,
    "hummus": 0.00,
    "sauce": 0.00,
    "salad": 0.60,
    "popcorn": 0.70,
    "bread": 0.30,
    "default": 0.15
}

# Power-law exponent n for axisymmetric dish profile z(r) = H * (r / R)^n.
# Full-disk average depth ratio is alpha = n / (n + 2) = 0.70 at n = 14 / 3.
CAVITY_PROFILE_EXPONENT = 14.0 / 3.0


def get_food_porosity(label: str) -> float:
    """Returns informational reference packing void fraction using word-boundary longest-key matching."""
    name_lower = label.lower().strip()
    if name_lower in FOOD_POROSITY_TABLE:
        return FOOD_POROSITY_TABLE[name_lower]
    best_key = None
    for k in FOOD_POROSITY_TABLE:
        if k == "default":
            continue
        if re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", name_lower):
            if best_key is None or len(k) > len(best_key):
                best_key = k
    if best_key is not None:
        return FOOD_POROSITY_TABLE[best_key]
    return FOOD_POROSITY_TABLE["default"]


def fit_global_container_plane(
    container_box,
    points3d,
    food_masks=None,
    plate_circle=None,
    return_info=False
):
    """
    Fits a robust 3D plane across the container's OUTER RIM annulus (excluding food masks)
    so the plane represents the rim height cleanly without mixing in the recessed dish floor.
    Falls back to the full inscribed container region only if rim points are insufficient,
    labeling plane_source accordingly so downstream cavity modeling avoids double-counting.
    """
    if container_box is None and plate_circle is None:
        return (None, {"plane_source": "none"}) if return_info else None

    h_max, w_max = points3d.shape[:2]
    if plate_circle is not None:
        pcx, pcy, pr = float(plate_circle[0]), float(plate_circle[1]), float(plate_circle[2])
        rx_box, ry_box = max(1.0, pr), max(1.0, pr)
    else:
        x1, y1, x2, y2 = container_box.astype(int)
        x1 = max(0, min(x1, w_max - 1))
        x2 = max(0, min(x2, w_max))
        y1 = max(0, min(y1, h_max - 1))
        y2 = max(0, min(y2, h_max))
        pcx = 0.5 * (x1 + x2)
        pcy = 0.5 * (y1 + y2)
        rx_box = max(1.0, 0.5 * (x2 - x1))
        ry_box = max(1.0, 0.5 * (y2 - y1))

    uu, vv = np.meshgrid(np.arange(w_max), np.arange(h_max))
    norm_rad = np.sqrt(((uu - pcx) / rx_box) ** 2 + ((vv - pcy) / ry_box) ** 2)

    valid_depth = (
        ~np.isnan(points3d).any(axis=-1)
        & np.isfinite(points3d).all(axis=-1)
        & (points3d[:, :, 2] > 0.05)
    )
    food_union = np.zeros((h_max, w_max), dtype=bool)
    if food_masks is not None and len(food_masks) > 0:
        for fmask in food_masks:
            food_union |= fmask.astype(bool)

    # Primary: isolate outer rim annulus (0.88R - 1.03R) with tight scale-aware tolerance
    rim_mask = (norm_rad >= 0.88) & (norm_rad <= 1.03) & valid_depth & (~food_union)
    pts_rim = points3d[rim_mask]
    plane_source = "rim_annulus"
    pts_cand = pts_rim

    if pts_cand.shape[0] < 50:
        # Fallback: full inscribed container region (may mix rim and recessed floor)
        interior_mask = (norm_rad <= 1.0) & valid_depth & (~food_union)
        pts_cand = points3d[interior_mask]
        plane_source = "interior_mixed"

    if pts_cand.shape[0] < 50:
        return (None, {"plane_source": "insufficient_points"}) if return_info else None

    # Tight tolerance (4 mm minimum, or 1.2% of median depth) so a 12 mm cavity floor
    # is rejected as outliers when fitting a rim plane.
    median_z = float(np.median(pts_cand[:, 2]))
    inlier_thresh = max(0.004, 0.012 * median_z)
    plane, pts_inliers = fit_plane_ransac_svd(pts_cand, inlier_thresh=inlier_thresh, max_trials=100, seed=42)
    if plane is None:
        return (None, {"plane_source": "fit_failed"}) if return_info else None

    n, d = plane
    # Compute 3D rim center by projecting inlier points onto the fitted plane (or raycasting (pcx, pcy))
    in_plane_pts = pts_inliers - np.outer(pts_inliers @ n + d, n)
    # A missing arc biases the sample centroid. Use the fitted rim centre ray.
    rim_center_3d = in_plane_pts.mean(axis=0)
    center_ray = points3d[int(np.clip(round(pcy), 0, h_max-1)),
                          int(np.clip(round(pcx), 0, w_max-1))]
    if np.isfinite(center_ray).all() and center_ray @ n > 0 and d < 0:
        rim_center_3d = center_ray * (-d / (center_ray @ n))

    info = {
        "plane_source": plane_source,
        "rim_center_3d": rim_center_3d,
        "inlier_points": int(pts_inliers.shape[0]),
        "inlier_thresh_m": round(float(inlier_thresh), 4)
    }
    return (plane, info) if return_info else plane


def _compute_percentile_baseline_volume(Z_food_cm, fx, fy):
    """Fallback volume integration using the 95th percentile of food depth as base plane."""
    z_ref = float(np.percentile(Z_food_cm, 95))
    Z_top_cm = np.minimum(Z_food_cm, z_ref)
    heights = np.maximum(0.0, z_ref - Z_top_cm)
    frustum_areas_cm2 = (z_ref ** 2 + z_ref * Z_top_cm + Z_top_cm ** 2) / (3.0 * fx * fy)
    # Use z_ref^2 consistently with the reference base plane (not closer Z_food^2)
    pixel_areas_cm2 = np.full_like(Z_food_cm, (z_ref ** 2) / (fx * fy), dtype=np.float64)
    bulk_volume = float(np.sum(frustum_areas_cm2 * heights))
    return bulk_volume, pixel_areas_cm2


def calculate_volumetric_weight(
    mask_bool,
    depth_map_calibrated,
    fx,
    fy,
    cx,
    cy,
    label,
    base_plane=None,
    cavity_depth_cm=0.0,
    container_radius_cm=None,
    rim_center_3d=None,
    plane_source="unknown",
    bulk_density=None
):
    """
    Calculates 3D volume (cm^3) and mass (g) of a segmented food item:
      1. Above-rim volume via exact perspective frustum column integration.
      2. Contact footprint via the exact tilted-plane Jacobian dA = Z^2 / (fx * fy * |n . q|).
      3. Optional below-rim cavity volume using the exact pixel-wise axisymmetric power-law
         dish profile h_cav(r) = H * (1 - (r / R)^n) (n = 14/3 => full-disk alpha = 0.70),
         ONLY when base_plane is an isolated rim_annulus plane with valid rim center and radius.
      4. Mass = V_bulk * rho_bulk using as-served bulk densities (no double-counting porosity).
    """
    if not np.any(mask_bool):
        return None

    food_indices = np.where(mask_bool)
    v_food = food_indices[0].astype(np.float64)
    u_food = food_indices[1].astype(np.float64)
    Z_food_cm_all = depth_map_calibrated[food_indices].astype(np.float64) * 100.0

    # Filter non-finite and non-positive depths (< 1 cm)
    valid_food = np.isfinite(Z_food_cm_all) & (Z_food_cm_all > 1.0)
    if int(np.sum(valid_food)) == 0:
        return None

    u_food = u_food[valid_food]
    v_food = v_food[valid_food]
    Z_food_cm = Z_food_cm_all[valid_food]

    used_plane = False
    ray_pts_cm = None
    pixel_areas_cm2 = None
    volume_above_cm3 = 0.0

    if base_plane is not None:
        n, d_plane = base_plane
        ray_dir = np.stack([
            (u_food - cx) / fx,
            (v_food - cy) / fy,
            np.ones_like(u_food, dtype=np.float64)
        ], axis=1)
        denom = ray_dir @ n
        cand_ray = denom > 0.01
        if np.any(cand_ray):
            t_cand = -d_plane / denom[cand_ray]
            Z_cand_cm = (t_cand * ray_dir[cand_ray, 2]) * 100.0
            # Require positive intersection depth in front of camera (> 1 cm)
            pos_mask = np.isfinite(Z_cand_cm) & (Z_cand_cm > 1.0)
            if int(np.sum(pos_mask)) > (0.5 * len(u_food)):
                ray_dir_v = ray_dir[cand_ray][pos_mask]
                denom_v = denom[cand_ray][pos_mask]
                Z_plane_cm = Z_cand_cm[pos_mask]
                Z_food_v = Z_food_cm[cand_ray][pos_mask]
                Z_top_cm = np.minimum(Z_food_v, Z_plane_cm)
                heights = np.maximum(Z_plane_cm - Z_top_cm, 0.0)
                # Exact mean slice area for a frustum with constant endpoint depths
                frustum_areas_cm2 = (Z_plane_cm ** 2 + Z_plane_cm * Z_top_cm + Z_top_cm ** 2) / (3.0 * fx * fy)
                # Exact local plane area element dA / (du dv) for p = Z_plane * ray_dir
                pixel_areas_cm2 = Z_plane_cm ** 2 / (fx * fy * denom_v)
                volume_above_cm3 = float(np.sum(frustum_areas_cm2 * heights))
                ray_pts_cm = Z_plane_cm[:, None] * ray_dir_v
                used_plane = True

                # A valid rim plane is still valid for food flush with or below it.

    if not used_plane:
        volume_above_cm3, pixel_areas_cm2 = _compute_percentile_baseline_volume(Z_food_cm, fx, fy)

    contact_area_cm2 = float(np.sum(pixel_areas_cm2))

    # Below-rim cavity integral using exact pixel-wise power-law dish profile z(r) = H * (r / R)^n
    cavity_volume_cm3 = 0.0
    cavity_applied = False
    below_floor_fraction = None
    median_surface_cm = None
    cavity_skip_reason = None
    if cavity_depth_cm is None:
        cavity_skip_reason = "depth_unavailable"
    elif cavity_depth_cm > 0.0:
        if not used_plane:
            cavity_skip_reason = "no_plane_intersection"
        elif plane_source != "rim_annulus":
            cavity_skip_reason = f"plane_source_{plane_source}"
        elif container_radius_cm is None or container_radius_cm <= 0.0 or rim_center_3d is None:
            cavity_skip_reason = "missing_rim_geometry"
        else:
            rim_center_cm = np.asarray(rim_center_3d, dtype=np.float64) * 100.0
            r_cm = np.linalg.norm(ray_pts_cm - rim_center_cm[None, :], axis=1)
            r_norm = np.clip(r_cm / float(container_radius_cm), 0.0, 1.0)
            local_cavity_depth_cm = float(cavity_depth_cm) * (1.0 - r_norm ** CAVITY_PROFILE_EXPONENT)
            # A surface below the rim does not fill the entire well.
            gap = np.maximum(Z_food_v - Z_plane_cm, 0.0) * denom_v
            offset = (Z_plane_cm - Z_food_v) * denom_v
            median_surface_cm = float(np.median(offset))
            below_floor_fraction = float(np.mean(offset < -local_cavity_depth_cm))
            filled = np.maximum(local_cavity_depth_cm - gap, 0.0)
            cavity_volume_cm3 = float(np.sum(pixel_areas_cm2 * filled))
            cavity_applied = True
    else:
        cavity_skip_reason = "flat_container"

    bulk_volume = volume_above_cm3 + cavity_volume_cm3

    # Mass from as-served bulk density (voids already included; no double-counting porosity)
    ref_porosity = get_food_porosity(label)
    density_bulk = get_food_density(label) if bulk_density is None else float(bulk_density)
    if not np.isfinite(density_bulk) or density_bulk <= 0:
        raise ValueError("Invalid bulk density")
    weight_g = bulk_volume * density_bulk

    # Query USDA FoodData Central using unrounded weight
    macros = calculate_macros(label, weight_g)

    return {
        "label": label,
        "pixel_count": int(np.sum(valid_food)),
        "mean_depth_cm": float(np.mean(Z_food_cm)),
        "volume_above_cm3": round(volume_above_cm3, 1),
        "cavity_volume_cm3": round(cavity_volume_cm3, 1),
        "contact_area_cm2": round(contact_area_cm2, 1),
        "cavity_applied": cavity_applied,
        "median_surface_above_rim_cm": median_surface_cm,
        "below_floor_fraction": below_floor_fraction,
        "cavity_skip_reason": cavity_skip_reason,
        "plane_source": plane_source if used_plane else "percentile_fallback",
        "bulk_volume_cm3": round(bulk_volume, 1),
        "porosity": 0.0,
        "reference_porosity": ref_porosity,
        "net_volume_cm3": round(bulk_volume, 1),
        "density_g_cm3": density_bulk,
        "density_basis": "bulk_as_served",
        "weight_g": round(weight_g, 1),
        "weight_g_raw": float(weight_g),
        "macros": macros
    }


def estimate_cavity(points, masks, plane, info, radius_cm):
    """Estimate the central depth from exposed dish sectors, excluding food.
    The radial shape is a prior, not a measured full reconstruction.
    """
    if plane is None or info.get("plane_source") != "rim_annulus" or not radius_cm:
        return None, "no_circular_rim", 0
    n, d = plane
    exposed = ~np.logical_or.reduce(masks)
    pts = points[exposed]
    pts = pts[np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0.05)]
    center = info["rim_center_3d"]
    delta = (pts - center) * 100.
    depth = (pts @ n + d) * 100.
    radial = delta - depth[:, None] * n
    r = np.linalg.norm(radial, axis=1) / radius_cm
    keep = (r < 0.85) & (r > 0.05)
    if keep.sum() < 100:
        return None, "insufficient_exposure", 0
    axis = np.cross(n, [0., 1., 0.])
    angle = np.arctan2(radial[keep] @ np.cross(n, axis), radial[keep] @ axis)
    sector = np.floor((angle + np.pi) * 6 / np.pi).astype(int) % 12
    estimates = depth[keep] / (1 - r[keep] ** CAVITY_PROFILE_EXPONENT)
    samples = [np.median(estimates[sector == j]) for j in range(12)
               if np.count_nonzero(sector == j) >= 20]
    count = len(samples)
    if count < 4:
        return None, "insufficient_sectors", count
    h = float(np.median(samples))
    if h <= 0 or h >= radius_cm:
        return None, "unresolved_depth", count
    return h, "exposed_plate_fit", count
