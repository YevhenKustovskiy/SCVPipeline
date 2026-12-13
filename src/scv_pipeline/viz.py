from __future__ import annotations

import colorsys
from pathlib import Path
from typing import Any
import cv2
import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch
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
    "inhibition_zone": "IZ",
    "disc": "AD",
    "halo": "IH",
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


def _bgr_to_rgb01(bgr: tuple[int, int, int]) -> tuple[float, float, float]:
    b, g, r = bgr
    return (r / 255.0, g / 255.0, b / 255.0)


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


def _build_bottom_legend_bgr(
    width_px: int,
    detections: list[dict[str, Any]],
    kind: str,
    cmap_name: str,
) -> np.ndarray | None:
    """Render a horizontal Matplotlib legend bar matching width_px with Arial/sans-serif."""
    if kind == "unique" or not detections:
        return None

    dpi = 150
    bar_h_px = int(np.clip(width_px * 0.11, 120, 220))
    fig_w = max(width_px / dpi, 3.0)
    fig_h = max(bar_h_px / dpi, 0.85)

    scale = max(0.75, width_px / 1200.0)
    label_fs = float(np.clip(11.0 * scale, 10.0, 22.0))
    tick_fs = float(np.clip(9.5 * scale, 9.0, 18.0))

    legend_rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    }

    with matplotlib.rc_context(legend_rc):
        fig = Figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="#FFFFFF")
        canvas = FigureCanvasAgg(fig)

        if kind == "class":
            seen: dict[tuple[int, str], tuple[int, float, float, float]] = {}
            for det in detections:
                cid = int(det.get("class_id") or 0)
                cname = str(det.get("class_name") or f"class_{cid}")
                key = (cid, cname)
                if key not in seen:
                    bgr = OKABE_ITO_BGR[cid % len(OKABE_ITO_BGR)]
                    seen[key] = (1, *_bgr_to_rgb01(bgr))
                else:
                    cnt, r, g, b = seen[key]
                    seen[key] = (cnt + 1, r, g, b)

            ax = fig.add_axes([0.02, 0.06, 0.96, 0.88])
            ax.set_facecolor("#FFFFFF")
            ax.axis("off")

            patches = [
                Patch(
                    facecolor=(r, g, b),
                    edgecolor="#111111",
                    linewidth=1.0,
                    label=f"{_short_class_label(cname)} ({cname}, n={cnt})",
                )
                for (_, cname), (cnt, r, g, b) in seen.items()
            ]
            ncols = min(max(len(patches), 1), 4)
            leg = ax.legend(
                handles=patches,
                loc="center",
                ncol=ncols,
                frameon=False,
                fontsize=label_fs,
                handlelength=1.6,
                columnspacing=1.5,
            )
            for text in leg.get_texts():
                text.set_color("#111111")

        elif kind in {"confidence", "spatial"}:
            ax = fig.add_axes([0.06, 0.44, 0.88, 0.22])
            cmap = matplotlib.colormaps.get_cmap(cmap_name)
            if kind == "confidence":
                vals = [float(d.get("confidence", 0.0)) for d in detections]
                vmin, vmax = min(vals), max(vals)
                if abs(vmax - vmin) < 1e-6:
                    vmin, vmax = 0.0, 1.0
                label = f"Confidence ({cmap_name})"
            else:
                vmin, vmax = 0.0, 1.0
                label = f"Spatial position: Top-Left -> Bottom-Right ({cmap_name})"

            sm = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
            cbar = fig.colorbar(sm, cax=ax, orientation="horizontal")
            cbar.ax.set_title(label, color="#111111", fontsize=label_fs, fontweight="bold", pad=6)
            cbar.ax.tick_params(colors="#111111", labelsize=tick_fs, length=4, width=1.0)
            cbar.outline.set_edgecolor("#222222")
            cbar.outline.set_linewidth(1.0)
        else:
            return None

        canvas.draw()
        buf = np.asarray(canvas.buffer_rgba())

    legend_bgr = cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)
    if legend_bgr.shape[1] != width_px:
        legend_bgr = cv2.resize(legend_bgr, (width_px, legend_bgr.shape[0]), interpolation=cv2.INTER_AREA)
    return legend_bgr


def _extract_local_mask(
    det: dict[str, Any],
    *,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    crop_offset_x: int,
    crop_offset_y: int,
    ch: int,
    cw: int,
) -> np.ndarray:
    """Build a (ch, cw) uint8 mask from either det['mask_crop'] or det['mask']."""
    local_mask = np.zeros((ch, cw), dtype=np.uint8)
    mask_crop = det.get("mask_crop")

    if mask_crop is not None:
        m_arr = np.asarray(mask_crop, dtype=np.uint8)
        if m_arr.size > 0 and x2 > x1 and y2 > y1:
            mh, mw = m_arr.shape[:2]
            paste_w = min(mw, x2 - x1)
            paste_h = min(mh, y2 - y1)
            if paste_w > 0 and paste_h > 0:
                local_mask[y1 : y1 + paste_h, x1 : x1 + paste_w] = (
                    m_arr[0:paste_h, 0:paste_w] > 0
                ).astype(np.uint8)
        return local_mask

    full_m = det.get("mask")
    if full_m is not None:
        fy0, fx0 = crop_offset_y, crop_offset_x
        fy1 = min(full_m.shape[0], fy0 + ch)
        fx1 = min(full_m.shape[1], fx0 + cw)
        if fy1 > fy0 and fx1 > fx0:
            local_mask[0 : (fy1 - fy0), 0 : (fx1 - fx0)] = (
                full_m[fy0:fy1, fx0:fx1] > 0
            ).astype(np.uint8)
    return local_mask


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
    show_legend: bool = True,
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

        local_mask = _extract_local_mask(
            det,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            crop_offset_x=crop_offset_x,
            crop_offset_y=crop_offset_y,
            ch=ch,
            cw=cw,
        )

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

    if show_legend:
        legend_bgr = _build_bottom_legend_bgr(cw, detections, kind=kind, cmap_name=cmap)
        if legend_bgr is not None:
            boxes_img = np.vstack([boxes_img, legend_bgr])
            masks_img = np.vstack([masks_img, legend_bgr])
            combined_img = np.vstack([combined_img, legend_bgr])

    cv2.imwrite(str(out_dir / f"boxes_{prefix}.png"), boxes_img)
    cv2.imwrite(str(out_dir / f"masks_{prefix}.png"), masks_img)
    cv2.imwrite(str(out_dir / f"combined_{prefix}.png"), combined_img)
