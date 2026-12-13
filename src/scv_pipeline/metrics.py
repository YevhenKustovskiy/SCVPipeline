from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any
import pandas as pd

# Scalar descriptor keys produced by enrich_detections_with_phenotyping_descriptors
PHENOTYPING_DESCRIPTOR_KEYS: tuple[str, ...] = (
    # Morphology, margin complexity, radial symmetry & ellipse fit
    "has_mask_geometry",
    "bbox_width_px",
    "bbox_height_px",
    "bbox_area_px",
    "extent",
    "bbox_aspect",
    "equiv_diameter_px",
    "perimeter_px",
    "perimeter_to_area",
    "circularity",
    "hull_area_px",
    "hull_perimeter_px",
    "solidity",
    "convexity",
    "feret_max_px",
    "feret_min_px",
    "feret_aspect",
    "ellipse_major_px",
    "ellipse_minor_px",
    "ellipse_aspect_ratio",
    "eccentricity",
    "orientation_deg",
    "centroid_x_px",
    "centroid_y_px",
    "mean_radius_px",
    "max_radius_px",
    "radius_cv",
    # Dish-level spatial & neighbor crowding context
    "dist_to_dish_center_px",
    "norm_dist_to_dish_center",
    "nn_dist_px",
    "neighbors_in_radius",
)

_COLOR_CHANNELS: tuple[str, ...] = (
    "rgb_r",
    "rgb_g",
    "rgb_b",
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "lab_l",
    "lab_a",
    "lab_b",
    "gray",
)

_COLOR_STAT_SUFFIXES: tuple[str, ...] = (
    "mean",
    "std",
    "median",
    "iqr",
    "p10",
    "p90",
)


def _iter_color_descriptor_keys() -> list[str]:
    keys: list[str] = []
    for ch in _COLOR_CHANNELS:
        for stat in _COLOR_STAT_SUFFIXES:
            keys.append(f"col_{ch}_{stat}")
        keys.append(f"bg_{ch}_mean")
        keys.append(f"bg_{ch}_median")
        keys.append(f"delta_mean_{ch}")
        keys.append(f"delta_median_{ch}")
        keys.append(f"core_minus_rim_{ch}")
    return keys


COLOR_DESCRIPTOR_KEYS: tuple[str, ...] = tuple(_iter_color_descriptor_keys())

# Linear pixel keys that should also be exported in scaled physical units when scale is known
_SCALABLE_LINEAR_KEYS: tuple[str, ...] = (
    "diameter_px",
    "perimeter_px",
    "hull_perimeter_px",
    "feret_max_px",
    "feret_min_px",
    "ellipse_major_px",
    "ellipse_minor_px",
    "mean_radius_px",
    "max_radius_px",
    "dist_to_dish_center_px",
    "nn_dist_px",
)


def sanitize_filename_part(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "unknown"


def _clean_scalar(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return None if (math.isnan(val) or math.isinf(val)) else val
    return val


def build_detection_rows(
    *,
    image_name: str,
    mode: str,
    petri_dets: list[dict[str, Any]],
    target_dets: list[dict[str, Any]],
    scale_val: float | None,
    unit_label: str | None,
    scale_note: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    combined_dets = list(petri_dets) + list(target_dets)
    all_extra_keys = PHENOTYPING_DESCRIPTOR_KEYS + COLOR_DESCRIPTOR_KEYS

    for obj_idx, det in enumerate(combined_dets, start=1):
        row: dict[str, Any] = {
            "object_id": obj_idx,
            "image": image_name,
            "petri_dish_id": _clean_scalar(det.get("petri_dish_id")),
            "mode": mode,
            "source_model": det["source_model"],
            "class_id": det["class_id"],
            "class_name": det["class_name"],
            "confidence": _clean_scalar(det.get("confidence")),
            "area_px": _clean_scalar(det.get("area_px")),
            "diameter_px": _clean_scalar(det.get("diameter_px")),
            "bbox_x1": det["bbox_x1"],
            "bbox_y1": det["bbox_y1"],
            "bbox_x2": det["bbox_x2"],
            "bbox_y2": det["bbox_y2"],
            "scale_source": scale_note,
        }

        for key in all_extra_keys:
            row[key] = _clean_scalar(det.get(key))

        if scale_val is not None and unit_label is not None:
            s = float(scale_val)
            unit_key = sanitize_filename_part(unit_label)
            area_val = _clean_scalar(det.get("area_px"))
            row[f"area_{unit_key}2"] = (
                round(float(area_val) * (s ** 2), 4) if area_val is not None else None
            )
            for px_key in _SCALABLE_LINEAR_KEYS:
                raw_val = _clean_scalar(det.get(px_key))
                base_name = px_key[:-3] if px_key.endswith("_px") else px_key
                row[f"{base_name}_{unit_key}"] = (
                    round(float(raw_val) * s, 3) if raw_val is not None else None
                )
            row["unit"] = unit_label
            row["units_per_pixel"] = s

        rows.append(row)

    return rows


def export_detection_csvs(rows: list[dict[str, Any]], out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    df_all = pd.DataFrame(rows)
    df_all.to_csv(out_dir / "all_detections.csv", index=False)

    if not df_all.empty and "class_name" in df_all.columns:
        for cls_name, df_cls in df_all.groupby("class_name", sort=True):
            cls_path = out_dir / f"class_{sanitize_filename_part(str(cls_name))}.csv"
            df_cls.to_csv(cls_path, index=False)

    return df_all
