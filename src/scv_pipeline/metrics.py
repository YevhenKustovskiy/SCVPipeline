from __future__ import annotations

import re
from pathlib import Path
from typing import Any
import pandas as pd


def sanitize_filename_part(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "unknown"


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

    for obj_idx, det in enumerate(combined_dets, start=1):
        row: dict[str, Any] = {
            "object_id": obj_idx,
            "image": image_name,
            "petri_dish_id": det.get("petri_dish_id"),
            "mode": mode,
            "source_model": det["source_model"],
            "class_id": det["class_id"],
            "class_name": det["class_name"],
            "confidence": det["confidence"],
            "area_px": det["area_px"],
            "diameter_px": det["diameter_px"],
            "bbox_x1": det["bbox_x1"],
            "bbox_y1": det["bbox_y1"],
            "bbox_x2": det["bbox_x2"],
            "bbox_y2": det["bbox_y2"],
            "scale_source": scale_note,
        }
        if scale_val is not None and unit_label is not None:
            unit_key = sanitize_filename_part(unit_label)
            row[f"area_{unit_key}2"] = round(float(det["area_px"]) * (scale_val ** 2), 4)
            row[f"diameter_{unit_key}"] = round(float(det["diameter_px"]) * scale_val, 3)
            row["unit"] = unit_label
            row["units_per_pixel"] = scale_val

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
