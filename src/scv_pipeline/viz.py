from __future__ import annotations

import colorsys
from pathlib import Path
from typing import Any
import cv2
import matplotlib
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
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


def _bgr_to_rgb01(bgr: tuple[int, int, int]) -> tuple[float, float, float]:
    b, g, r = bgr
    return (r / 255.0, g / 255.0, b / 255.0)


def _build_bottom_legend_bgr(
    width_px: int,
    detections: list[dict[str, Any]],
    kind: str,
    cmap_name: str,
) -> np.ndarray | None:
    """Render a compact horizontal Matplotlib legend bar matching width_px."""
    if kind == "unique" or not detections:
        return None

    dpi = 150
    bar_h_px = int(np.clip(width_px * 0.065, 56, 110))
    fig_w = max(width_px / dpi, 3.0)
    fig_h = max(bar_h_px / dpi, 0.45)

    fig = Figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="#141414")
    canvas = matplotlib.backends.backend_agg.FigureCanvasAgg(fig)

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

        ax = fig.add_axes([0.02, 0.1, 0.96, 0.8])
        ax.set_facecolor("#141414")
        ax.axis("off")

        patches = [
            Patch(
                facecolor=(r, g, b),
                edgecolor="white",
                linewidth=0.6,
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
            fontsize=max(6.5, min(9.5, fig_w * 1.1)),
            handlelength=1.2,
            columnspacing=1.2,
        )
        for text in leg.get_texts():
            text.set_color("#F2F2F2")

    elif kind in {"confidence", "spatial"}:
        ax = fig.add_axes([0.08, 0.42, 0.84, 0.28])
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
        cbar.set_label(label, color="#F2F2F2", fontsize=max(7.0, min(9.5, fig_w * 1.1)))
        cbar.ax.tick_params(colors="#F2F2F2", labelsize=max(6.5, min(8.5, fig_w * 1.0)))
        cbar.outline.set_edgecolor("#666666")
    else:
        return None

    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba())
    legend_bgr = cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)
    if legend_bgr.shape[1] != width_px:
        legend_bgr = cv2.resize(legend_bgr, (width_px, legend_bgr.shape[0]), interpolation=cv2.INTER_AREA)
    return legend_bgr
