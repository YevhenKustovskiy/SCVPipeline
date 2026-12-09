from __future__ import annotations

from pathlib import Path
from typing import Any
import cv2
import numpy as np


def render_dish_visualizations(
    crop_bgr: np.ndarray,
    crop_offset_x: int,
    crop_offset_y: int,
    detections: list[dict[str, Any]],
    out_dir: Path,
    prefix: str,
) -> None:
    """Save boxes-only, masks-only, and combined boxes+masks images for a region."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ch, cw = crop_bgr.shape[:2]

    boxes_img = crop_bgr.copy()
    masks_img = crop_bgr.copy()
    combined_img = crop_bgr.copy()

    OKABE_ITO_RGB = [
        (230, 159, 0),    # Orange
        (86, 180, 233),   # Sky Blue
        (0, 158, 115),    # Bluish Green
        (240, 228, 66),   # Yellow
        (0, 114, 178),    # Blue
        (213, 94, 0),     # Vermilion
        (204, 121, 167),  # Reddish Purple
    ]

    # Convert RGB -> BGR for OpenCV drawing functions
    palette = [(b, g, r) for (r, g, b) in OKABE_ITO_RGB]

    overlay_masks = np.zeros_like(crop_bgr, dtype=np.uint8)
    overlay_combined = np.zeros_like(crop_bgr, dtype=np.uint8)

    for idx, det in enumerate(detections, start=1):
        color = palette[int(det["class_id"]) % len(palette)]

        x1 = int(np.clip(det["bbox_x1"] - crop_offset_x, 0, cw))
        y1 = int(np.clip(det["bbox_y1"] - crop_offset_y, 0, ch))
        x2 = int(np.clip(det["bbox_x2"] - crop_offset_x, 0, cw))
        y2 = int(np.clip(det["bbox_y2"] - crop_offset_y, 0, ch))

        full_m = det["mask"]
        fy0, fx0 = crop_offset_y, crop_offset_x
        fy1 = min(full_m.shape[0], fy0 + ch)
        fx1 = min(full_m.shape[1], fx0 + cw)
        local_mask = np.zeros((ch, cw), dtype=np.uint8)
        if fy1 > fy0 and fx1 > fx0:
            local_mask[0 : (fy1 - fy0), 0 : (fx1 - fx0)] = full_m[fy0:fy1, fx0:fx1]

        mask_bool = local_mask > 0
        diam_str = det.get("diam_display", f"{det['diameter_px']:.1f}px")
        label = f"{det['class_name']} #{idx} d={diam_str}"

        cv2.rectangle(boxes_img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            boxes_img, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
        )

        overlay_masks[mask_bool] = color
        contours, _ = cv2.findContours(local_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(masks_img, contours, -1, color, 2)

        overlay_combined[mask_bool] = color
        cv2.drawContours(combined_img, contours, -1, color, 2)
        cv2.rectangle(combined_img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            combined_img, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
        )

    masks_img = cv2.addWeighted(masks_img, 1.0, overlay_masks, 0.40, 0)
    combined_img = cv2.addWeighted(combined_img, 1.0, overlay_combined, 0.35, 0)

    cv2.imwrite(str(out_dir / f"boxes_{prefix}.png"), boxes_img)
    cv2.imwrite(str(out_dir / f"masks_{prefix}.png"), masks_img)
    cv2.imwrite(str(out_dir / f"combined_{prefix}.png"), combined_img)
