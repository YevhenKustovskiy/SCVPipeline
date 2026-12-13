from __future__ import annotations

import math
from typing import Any
import cv2
import numpy as np


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if (math.isnan(f) or math.isinf(f)) else f


def _channel_stats(vals: np.ndarray, prefix: str) -> dict[str, float | None]:
    """Compute robust summary statistics for a 1D array of pixel values."""
    if vals.size == 0:
        return {
            f"{prefix}_mean": None,
            f"{prefix}_std": None,
            f"{prefix}_median": None,
            f"{prefix}_iqr": None,
            f"{prefix}_p10": None,
            f"{prefix}_p90": None,
        }
    arr = vals.astype(np.float64)
    p10, p25, med, p75, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
    return {
        f"{prefix}_mean": round(float(np.mean(arr)), 4),
        f"{prefix}_std": round(float(np.std(arr)), 4),
        f"{prefix}_median": round(float(med), 4),
        f"{prefix}_iqr": round(float(p75 - p25), 4),
        f"{prefix}_p10": round(float(p10), 4),
        f"{prefix}_p90": round(float(p90), 4),
    }


def _compute_contour_and_shape_features(
    mask_crop: np.ndarray,
    x1_local: int,
    y1_local: int,
    offset_x: int,
    offset_y: int,
) -> dict[str, Any]:
    """Compute colony size, margin complexity, radial symmetry, and ellipse descriptors."""
    mask_bin = (mask_crop > 0).astype(np.uint8)
    bh, bw = mask_bin.shape[:2]
    area_px = int(np.count_nonzero(mask_bin))

    feats: dict[str, Any] = {
        "has_mask_geometry": bool(area_px > 0 and min(bh, bw) > 1),
        "area_px": float(area_px),
        "bbox_width_px": int(bw),
        "bbox_height_px": int(bh),
        "bbox_area_px": int(bw * bh),
        "extent": round(float(area_px / max(bw * bh, 1)), 6),
        "bbox_aspect": round(float(max(bw, bh) / max(min(bw, bh), 1)), 4),
        "equiv_diameter_px": round(float(2.0 * math.sqrt(max(area_px, 0) / math.pi)), 3),
        "perimeter_px": None,
        "perimeter_to_area": None,
        "circularity": None,
        "hull_area_px": None,
        "hull_perimeter_px": None,
        "solidity": None,
        "convexity": None,
        "feret_max_px": None,
        "feret_min_px": None,
        "feret_aspect": None,
        "ellipse_major_px": None,
        "ellipse_minor_px": None,
        "ellipse_aspect_ratio": None,
        "eccentricity": None,
        "orientation_deg": None,
        "centroid_x_px": None,
        "centroid_y_px": None,
        "mean_radius_px": None,
        "max_radius_px": None,
        "radius_cv": None,
    }

    if area_px <= 0:
        return feats

    # Centroid in local and full-image coordinates
    ys_l, xs_l = np.nonzero(mask_bin)
    cx_l = float(np.mean(xs_l))
    cy_l = float(np.mean(ys_l))
    cx_full = float(x1_local + offset_x) + cx_l
    cy_full = float(y1_local + offset_y) + cy_l
    feats["centroid_x_px"] = round(cx_full, 2)
    feats["centroid_y_px"] = round(cy_full, 2)

    # Radial distance distribution from centroid across foreground pixels
    radii = np.hypot(xs_l.astype(np.float64) - cx_l, ys_l.astype(np.float64) - cy_l)
    mean_r = float(np.mean(radii))
    max_r = float(np.max(radii))
    std_r = float(np.std(radii))
    feats["mean_radius_px"] = round(mean_r, 3)
    feats["max_radius_px"] = round(max_r, 3)
    feats["radius_cv"] = round(float(std_r / mean_r), 4) if mean_r > 1e-6 else None

    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return feats

    main_cnt = max(contours, key=cv2.contourArea)
    perim = float(cv2.arcLength(main_cnt, closed=True))
    if perim > 1e-6:
        feats["perimeter_px"] = round(perim, 3)
        feats["perimeter_to_area"] = round(float(perim / max(area_px, 1)), 5)
        # Clamp at 1.0 to guard against digital grid stair-step artifacts on tiny masks
        circ = (4.0 * math.pi * area_px) / (perim * perim)
        feats["circularity"] = round(min(float(circ), 1.0), 4)

    # Convex hull descriptors (solidity & convexity)
    hull = cv2.convexHull(main_cnt, returnPoints=True)
    hull_area = float(cv2.contourArea(hull))
    hull_perim = float(cv2.arcLength(hull, closed=True))
    if hull_area > 1e-6:
        feats["hull_area_px"] = round(hull_area, 2)
        feats["solidity"] = round(min(float(area_px / hull_area), 1.0), 4)
    if hull_perim > 1e-6:
        feats["hull_perimeter_px"] = round(hull_perim, 3)
        if perim > 1e-6:
            feats["convexity"] = round(min(float(hull_perim / perim), 1.0), 4)

    # Minimum-area rotated rectangle (Feret max/min spans)
    rect = cv2.minAreaRect(main_cnt)
    (_rx, _ry), (rw, rh), _rangle = rect
    feret_max = max(float(rw), float(rh))
    feret_min = min(float(rw), float(rh))
    if feret_max > 1e-6:
        feats["feret_max_px"] = round(feret_max, 3)
    if feret_min > 1e-6:
        feats["feret_min_px"] = round(feret_min, 3)
        feats["feret_aspect"] = round(feret_max / feret_min, 4)

    # Fitted ellipse (requires at least 5 contour points)
    if len(main_cnt) >= 5:
        try:
            (_ex, _ey), (ma, mi), angle = cv2.fitEllipse(main_cnt)
            major_axis = max(float(ma), float(mi))
            minor_axis = min(float(ma), float(mi))
            if major_axis > 1e-6 and minor_axis > 1e-6:
                feats["ellipse_major_px"] = round(major_axis, 3)
                feats["ellipse_minor_px"] = round(minor_axis, 3)
                feats["ellipse_aspect_ratio"] = round(major_axis / minor_axis, 4)
                ratio_sq = min((minor_axis / major_axis) ** 2, 1.0)
                feats["eccentricity"] = round(math.sqrt(max(0.0, 1.0 - ratio_sq)), 4)
                feats["orientation_deg"] = round(float(angle), 2)
        except cv2.error:
            pass

    return feats


def _compute_color_and_shading_features(
    crop_bgr: np.ndarray,
    mask_crop: np.ndarray,
    x1_local: int,
    y1_local: int,
    x2_local: int,
    y2_local: int,
    ring_pad_px: int = 8,
) -> dict[str, Any]:
    """Extract interior color stats (RGB, HSV, LAB), core-vs-rim contrast, and agar bg delta."""
    feats: dict[str, Any] = {}
    ch, cw = crop_bgr.shape[:2]
    if x2_local <= x1_local or y2_local <= y1_local or cw == 0 or ch == 0:
        return feats

    # Pad local ROI slightly to sample a surrounding agar background ring
    rx0 = max(0, x1_local - ring_pad_px)
    ry0 = max(0, y1_local - ring_pad_px)
    rx1 = min(cw, x2_local + ring_pad_px)
    ry1 = min(ch, y2_local + ring_pad_px)

    roi_bgr = crop_bgr[ry0:ry1, rx0:rx1]
    if roi_bgr.size == 0:
        return feats

    rh, rw = roi_bgr.shape[:2]
    roi_mask = np.zeros((rh, rw), dtype=np.uint8)

    ox_in_roi = x1_local - rx0
    oy_in_roi = y1_local - ry0
    m_bin = (mask_crop > 0).astype(np.uint8)
    mh, mw = m_bin.shape[:2]
    paste_w = min(mw, rw - ox_in_roi)
    paste_h = min(mh, rh - oy_in_roi)
    if paste_w <= 0 or paste_h <= 0:
        return feats

    roi_mask[oy_in_roi : oy_in_roi + paste_h, ox_in_roi : ox_in_roi + paste_w] = m_bin[
        0:paste_h, 0:paste_w
    ]

    fg_bool = roi_mask > 0
    if not np.any(fg_bool):
        return feats

    # Surrounding agar ring: dilated mask minus foreground mask
    k_size = max(3, (ring_pad_px // 2) * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    dilated = cv2.dilate(roi_mask, kernel, iterations=1) > 0
    ring_bool = dilated & (~fg_bool)

    # Eroded core vs. outer rim (useful for dome/3D shading and bull's-eye / translucent rim phenotyping)
    eroded = cv2.erode(roi_mask, kernel, iterations=1) > 0
    rim_bool = fg_bool & (~eroded)
    has_core_rim = bool(np.any(eroded) and np.any(rim_bool))

    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    channel_maps: dict[str, np.ndarray] = {
        "rgb_r": roi_rgb[:, :, 0],
        "rgb_g": roi_rgb[:, :, 1],
        "rgb_b": roi_rgb[:, :, 2],
        "hsv_h": roi_hsv[:, :, 0],
        "hsv_s": roi_hsv[:, :, 1],
        "hsv_v": roi_hsv[:, :, 2],
        "lab_l": roi_lab[:, :, 0],
        "lab_a": roi_lab[:, :, 1],
        "lab_b": roi_lab[:, :, 2],
        "gray": roi_gray,
    }

    for ch_name, ch_arr in channel_maps.items():
        fg_vals = ch_arr[fg_bool]
        feats.update(_channel_stats(fg_vals, f"col_{ch_name}"))

        if np.any(ring_bool):
            bg_vals = ch_arr[ring_bool]
            bg_mean = float(np.mean(bg_vals))
            bg_med = float(np.median(bg_vals))
            feats[f"bg_{ch_name}_mean"] = round(bg_mean, 4)
            feats[f"bg_{ch_name}_median"] = round(bg_med, 4)
            feats[f"delta_mean_{ch_name}"] = round(float(np.mean(fg_vals)) - bg_mean, 4)
            feats[f"delta_median_{ch_name}"] = round(float(np.median(fg_vals)) - bg_med, 4)
        else:
            feats[f"bg_{ch_name}_mean"] = None
            feats[f"bg_{ch_name}_median"] = None
            feats[f"delta_mean_{ch_name}"] = None
            feats[f"delta_median_{ch_name}"] = None

        if has_core_rim:
            core_mean = float(np.mean(ch_arr[eroded]))
            rim_mean = float(np.mean(ch_arr[rim_bool]))
            feats[f"core_minus_rim_{ch_name}"] = round(core_mean - rim_mean, 4)
        else:
            feats[f"core_minus_rim_{ch_name}"] = None

    return feats


def _compute_dish_context_features(
    detections: list[dict[str, Any]],
    dish_w: int,
    dish_h: int,
) -> None:
    """Attach dish-level spatial position and neighbor-crowding metrics in-place."""
    n = len(detections)
    if n == 0:
        return

    dish_cx = 0.5 * float(max(dish_w, 1))
    dish_cy = 0.5 * float(max(dish_h, 1))
    dish_radius = 0.5 * math.hypot(float(max(dish_w, 1)), float(max(dish_h, 1)))

    centers: list[tuple[float, float] | None] = []
    for det in detections:
        cx = _safe_float(det.get("centroid_x_px"))
        cy = _safe_float(det.get("centroid_y_px"))
        if cx is None or cy is None:
            bx1 = _safe_float(det.get("bbox_x1"))
            by1 = _safe_float(det.get("bbox_y1"))
            bx2 = _safe_float(det.get("bbox_x2"))
            by2 = _safe_float(det.get("bbox_y2"))
            if None not in (bx1, by1, bx2, by2):
                cx = 0.5 * (bx1 + bx2)
                cy = 0.5 * (by1 + by2)
        centers.append((cx, cy) if (cx is not None and cy is not None) else None)

    valid_coords = [(i, c[0], c[1]) for i, c in enumerate(centers) if c is not None]
    crowding_radius_px = 0.15 * min(float(max(dish_w, 1)), float(max(dish_h, 1)))

    for i, det in enumerate(detections):
        c_i = centers[i]
        if c_i is None:
            det["dist_to_dish_center_px"] = None
            det["norm_dist_to_dish_center"] = None
            det["nn_dist_px"] = None
            det["neighbors_in_radius"] = None
            continue

        d_center = math.hypot(c_i[0] - dish_cx, c_i[1] - dish_cy)
        det["dist_to_dish_center_px"] = round(d_center, 2)
        det["norm_dist_to_dish_center"] = round(min(d_center / max(dish_radius, 1.0), 1.0), 4)

        dists = [
            math.hypot(c_i[0] - xj, c_i[1] - yj)
            for j, xj, yj in valid_coords
            if j != i
        ]
        if dists:
            det["nn_dist_px"] = round(min(dists), 2)
            det["neighbors_in_radius"] = int(sum(1 for d in dists if d <= crowding_radius_px))
        else:
            det["nn_dist_px"] = None
            det["neighbors_in_radius"] = 0


def enrich_detections_with_phenotyping_descriptors(
    *,
    detections: list[dict[str, Any]],
    region_bgr: np.ndarray,
    offset_x: int = 0,
    offset_y: int = 0,
    ring_pad_px: int = 8,
) -> list[dict[str, Any]]:
    """Compute and attach morphological, optical/color, and dish-context features."""
    if not detections or region_bgr is None or region_bgr.size == 0:
        return detections

    rh, rw = region_bgr.shape[:2]

    for det in detections:
        x1_l = int(np.clip(int(det["bbox_x1"]) - offset_x, 0, rw))
        y1_l = int(np.clip(int(det["bbox_y1"]) - offset_y, 0, rh))
        x2_l = int(np.clip(int(det["bbox_x2"]) - offset_x, 0, rw))
        y2_l = int(np.clip(int(det["bbox_y2"]) - offset_y, 0, rh))

        mask_crop = det.get("mask_crop")
        if mask_crop is None and det.get("mask") is not None:
            full_m = det["mask"]
            if x2_l > x1_l and y2_l > y1_l:
                mask_crop = (full_m[y1_l:y2_l, x1_l:x2_l] > 0).astype(np.uint8)

        if mask_crop is None:
            bw_f = max(0, x2_l - x1_l)
            bh_f = max(0, y2_l - y1_l)
            mask_crop = np.ones((bh_f, bw_f), dtype=np.uint8) if (bw_f > 0 and bh_f > 0) else np.zeros((0, 0), dtype=np.uint8)

        shape_feats = _compute_contour_and_shape_features(
            mask_crop=mask_crop,
            x1_local=x1_l,
            y1_local=y1_l,
            offset_x=offset_x,
            offset_y=offset_y,
        )
        color_feats = _compute_color_and_shading_features(
            crop_bgr=region_bgr,
            mask_crop=mask_crop,
            x1_local=x1_l,
            y1_local=y1_l,
            x2_local=x2_l,
            y2_local=y2_l,
            ring_pad_px=ring_pad_px,
        )

        # Preserve canonical area_px / diameter_px keys while exposing full descriptor set
        det.update(shape_feats)
        det.update(color_feats)
        if shape_feats.get("area_px") is not None:
            det["area_px"] = round(float(shape_feats["area_px"]), 2)
        if shape_feats.get("equiv_diameter_px") is not None:
            det["diameter_px"] = round(float(shape_feats["equiv_diameter_px"]), 2)

    _compute_dish_context_features(detections, dish_w=rw, dish_h=rh)
    return detections
