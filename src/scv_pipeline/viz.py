from __future__ import annotations

import colorsys
from pathlib import Path
from typing import Any
import cv2
import matplotlib
import numpy as np

OKABE_ITO_BGR: list[tuple[int, int, int]] = [
    (0, 159, 230),    # Orange       (230, 159, 0)
    (233, 180, 86),   # Sky Blue     (86, 180, 233)
    (115, 158, 0),    # Bluish Green (0, 158, 115)
    (66, 228, 240),   # Yellow       (240, 228, 66)
    (178, 114, 0),    # Blue         (0, 114, 178)
    (0, 94, 213),     # Vermilion    (213, 94, 0)
    (167, 121, 204),  # Reddish Purp (204, 121, 167)
]

_CLASS_SHORT_NAMES: dict[str, str] = {
    "petri_circle": "PC",
    "petri_rect": "PR",
    "bacterial_colony": "BC",
    "bacterial_lawn": "BL",
    "inhibition_zone":"IZ",
    "disc":"AD",
    "halo":"IH"
}


def _short_class_label(class_name: Any) -> str:
    name = str(class_name or "").strip().lower()
    if name in _CLASS_SHORT_NAMES:
        return _CLASS_SHORT_NAMES[name]
    tokens = [t for t in name.replace("-", "_").split("_") if t]
    if not tokens:
        return "O"
    if len(tokens) == 1:
        return tokens[0][0].upper()
    return "".join(t[0].upper() for t in tokens[:2])


def _compute_text_style(height: int, width: int) -> tuple[float, int, int]:
    """Scale font scale and stroke thickness smoothly from image dimensions."""
    ref_dim = max(float(min(height, width)), 1.0)
    font_scale = float(np.clip(ref_dim / 1400.0, 0.35, 1.35))
    text_thickness = max(1, int(round(font_scale * 2.0)))
    outline_thickness = text_thickness + 2
    return font_scale, text_thickness, outline_thickness


def _sample_cmap_bgr(cmap_name: str, value: float) -> tuple[int, int, int]:
    cmap = matplotlib.colormaps.get_cmap(cmap_name)
    v = float(np.clip(value, 0.0, 1.0))
    r, g, b, _ = cmap(v)
    return (int(round(b * 255)), int(round(g * 255)), int(round(r * 255)))


def _unique_detection_bgr(det_index: int) -> tuple[int, int, int]:
    """Generate a distinct BGR color per detection using golden-angle hue spacing."""
    golden_ratio_conj = 0.6180339887498949
    hue = ((det_index - 1) * golden_ratio_conj) % 1.0
    sat = 0.85
    val = 0.92
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return (int(round(b * 255)), int(round(g * 255)), int(round(r * 255)))


def _resolve_color(
    det: dict[str, Any],
    det_index: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    cw: int,
    ch: int,
    kind: str,
    cmap_name: str,
) -> tuple[int, int, int]:
    if kind == "class":
        class_idx = int(det.get("class_id") or 0)
        return OKABE_ITO_BGR[class_idx % len(OKABE_ITO_BGR)]
    if kind == "confidence":
        conf = float(det.get("confidence", 0.0))
        return _sample_cmap_bgr(cmap_name, conf)
    if kind == "spatial":
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        denom = max(float(cw + ch), 1.0)
        diag_norm = (cx + cy) / denom
        return _sample_cmap_bgr(cmap_name, diag_norm)
    if kind == "unique":
        return _unique_detection_bgr(det_index)
    raise ValueError(
        f"Unsupported visualization kind '{kind}'. Expected one of: 'class', 'confidence', 'spatial', 'unique'."
    )


def _draw_compact_label(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    font_scale: float,
    text_thickness: int,
    outline_thickness: int,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, text_thickness)
    max_x = max(2, img.shape[1] - text_w - 4)
    min_y = text_h + 4
    max_y = max(min_y, img.shape[0] - 4)
    tx = int(np.clip(x, 2, max_x))
    ty = int(np.clip(y, min_y, max_y))
    cv2.putText(img, text, (tx, ty), font, font_scale, (0, 0, 0), outline_thickness, cv2.LINE_AA)
    cv2.putText(img, text, (tx, ty), font, font_scale, color, text_thickness, cv2.LINE_AA)


def render_dish_visualizations(
    crop_bgr: np.ndarray,
    crop_offset_x: int,
    crop_offset_y: int,
    detections: list[dict[str, Any]],
    out_dir: Path,
    prefix: str,
    *,
    kind: str = "class",
    show_labels: bool = True,
    cmap: str = "viridis",
) -> None:
    """Save boxes-only, masks-only, and combined boxes+masks images for a region."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ch, cw = crop_bgr.shape[:2]

    boxes_img = crop_bgr.copy()
    masks_img = crop_bgr.copy()
    combined_img = crop_bgr.copy()

    overlay_masks = np.zeros_like(crop_bgr, dtype=np.uint8)
    overlay_combined = np.zeros_like(crop_bgr, dtype=np.uint8)

    font_scale, text_thickness, outline_thickness = _compute_text_style(ch, cw)
    line_thickness = max(1, int(round(min(ch, cw) / 600.0)))

    for idx, det in enumerate(detections, start=1):
        x1 = int(np.clip(det["bbox_x1"] - crop_offset_x, 0, cw))
        y1 = int(np.clip(det["bbox_y1"] - crop_offset_y, 0, ch))
        x2 = int(np.clip(det["bbox_x2"] - crop_offset_x, 0, cw))
        y2 = int(np.clip(det["bbox_y2"] - crop_offset_y, 0, ch))

        color = _resolve_color(
            det=det,
            det_index=idx,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            cw=cw,
            ch=ch,
            kind=kind,
            cmap_name=cmap,
        )

        full_m = det["mask"]
        fy0, fx0 = crop_offset_y, crop_offset_x
        fy1 = min(full_m.shape[0], fy0 + ch)
        fx1 = min(full_m.shape[1], fx0 + cw)
        local_mask = np.zeros((ch, cw), dtype=np.uint8)
        if fy1 > fy0 and fx1 > fx0:
            local_mask[0 : (fy1 - fy0), 0 : (fx1 - fx0)] = full_m[fy0:fy1, fx0:fx1]

        mask_bool = local_mask > 0
        short_label = f"{_short_class_label(det.get('class_name'))}#{idx}"

        cv2.rectangle(boxes_img, (x1, y1), (x2, y2), color, line_thickness)
        if show_labels:
            _draw_compact_label(
                boxes_img,
                short_label,
                x1,
                y1 - 4,
                color,
                font_scale,
                text_thickness,
                outline_thickness,
            )

        overlay_masks[mask_bool] = color
        contours, _ = cv2.findContours(local_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(masks_img, contours, -1, color, line_thickness)

        overlay_combined[mask_bool] = color
        cv2.drawContours(combined_img, contours, -1, color, line_thickness)
        cv2.rectangle(combined_img, (x1, y1), (x2, y2), color, line_thickness)
        if show_labels:
            _draw_compact_label(
                combined_img,
                short_label,
                x1,
                y1 - 4,
                color,
                font_scale,
                text_thickness,
                outline_thickness,
            )

    masks_img = cv2.addWeighted(masks_img, 1.0, overlay_masks, 0.40, 0)
    combined_img = cv2.addWeighted(combined_img, 1.0, overlay_combined, 0.35, 0)

    cv2.imwrite(str(out_dir / f"boxes_{prefix}.png"), boxes_img)
    cv2.imwrite(str(out_dir / f"masks_{prefix}.png"), masks_img)
    cv2.imwrite(str(out_dir / f"combined_{prefix}.png"), combined_img)
