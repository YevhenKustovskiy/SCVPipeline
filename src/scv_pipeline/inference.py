from __future__ import annotations

from typing import TYPE_CHECKING, Any
import cv2
import numpy as np
from sahi.predict import get_sliced_prediction

if TYPE_CHECKING:
    from .facade import PipelineConfig


def _build_record_from_mask_or_box(
    *,
    source_tag: str,
    cls_id: int,
    cls_name: str,
    conf: float | None,
    full_mask: np.ndarray,
    has_nonempty_mask: bool,
    fallback_bbox: tuple[float, float, float, float] | None,
    full_w: int,
    full_h: int,
    offset_x: int,
    offset_y: int,
) -> dict[str, Any] | None:
    if has_nonempty_mask:
        area_px = float(np.count_nonzero(full_mask))
        if area_px <= 0:
            return None
        equiv_diam_px = float(2.0 * np.sqrt(area_px / np.pi))
        bx, by, bw, bh = cv2.boundingRect(full_mask)
        x1_f, y1_f, x2_f, y2_f = int(bx), int(by), int(bx + bw), int(by + bh)
    else:
        if fallback_bbox is None:
            return None
        x1_b, y1_b, x2_b, y2_b = fallback_bbox
        x1_f = int(np.clip(round(x1_b + offset_x), 0, full_w))
        y1_f = int(np.clip(round(y1_b + offset_y), 0, full_h))
        x2_f = int(np.clip(round(x2_b + offset_x), 0, full_w))
        y2_f = int(np.clip(round(y2_b + offset_y), 0, full_h))
        bw = max(0, x2_f - x1_f)
        bh = max(0, y2_f - y1_f)
        if bw == 0 or bh == 0:
            return None
        full_mask[y1_f:y2_f, x1_f:x2_f] = 1
        mean_diam = 0.5 * (bw + bh)
        equiv_diam_px = float(mean_diam)
        area_px = float(np.pi * ((mean_diam / 2.0) ** 2))

    return {
        "source_model": source_tag,
        "class_id": cls_id,
        "class_name": cls_name,
        "confidence": round(conf, 4) if conf is not None else None,
        "area_px": round(area_px, 2),
        "diameter_px": round(equiv_diam_px, 2),
        "bbox_x1": x1_f,
        "bbox_y1": y1_f,
        "bbox_x2": x2_f,
        "bbox_y2": y2_f,
        "mask": full_mask,
    }


def parse_ultralytics_detections(
    res: Any,
    source_tag: str,
    full_w: int,
    full_h: int,
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[dict[str, Any]]:
    """Convert Ultralytics Results into detection records with full-image masks & boxes."""
    records: list[dict[str, Any]] = []
    if res is None:
        return records

    boxes = res.boxes
    has_masks = res.masks is not None and len(res.masks.data) > 0
    names = getattr(res, "names", {}) or {}

    n_det = len(res.masks.data) if has_masks else (len(boxes) if boxes is not None else 0)
    if n_det == 0:
        return records

    raw_masks = res.masks.data.cpu().numpy() if has_masks else None
    xyxy_arr = boxes.xyxy.cpu().numpy() if boxes is not None else None
    conf_arr = (
        boxes.conf.cpu().numpy()
        if (boxes is not None and boxes.conf is not None)
        else [None] * n_det
    )
    cls_arr = (
        boxes.cls.cpu().numpy().astype(int)
        if (boxes is not None and boxes.cls is not None)
        else [0] * n_det
    )

    roi_h, roi_w = (
        (int(res.orig_shape[0]), int(res.orig_shape[1]))
        if getattr(res, "orig_shape", None)
        else (full_h, full_w)
    )

    for i in range(n_det):
        cls_id = int(cls_arr[i])
        cls_name = str(names.get(cls_id, cls_id))
        conf = float(conf_arr[i]) if conf_arr[i] is not None else None

        full_mask = np.zeros((full_h, full_w), dtype=np.uint8)
        has_nonempty_mask = False

        if has_masks:
            m_resized = (
                cv2.resize(raw_masks[i], (roi_w, roi_h), interpolation=cv2.INTER_NEAREST) > 0.5
            ).astype(np.uint8)
            y0 = max(0, offset_y)
            x0 = max(0, offset_x)
            y1 = min(full_h, offset_y + roi_h)
            x1 = min(full_w, offset_x + roi_w)
            if y1 > y0 and x1 > x0:
                full_mask[y0:y1, x0:x1] = m_resized[0 : (y1 - y0), 0 : (x1 - x0)]
            has_nonempty_mask = bool(np.any(full_mask > 0))

        fallback_box = (
            tuple(float(v) for v in xyxy_arr[i])
            if (xyxy_arr is not None and len(xyxy_arr) > i)
            else None
        )

        rec = _build_record_from_mask_or_box(
            source_tag=source_tag,
            cls_id=cls_id,
            cls_name=cls_name,
            conf=conf,
            full_mask=full_mask,
            has_nonempty_mask=has_nonempty_mask,
            fallback_bbox=fallback_box,
            full_w=full_w,
            full_h=full_h,
            offset_x=offset_x,
            offset_y=offset_y,
        )
        if rec is not None:
            records.append(rec)

    return records


def parse_sahi_detections(
    sahi_res: Any,
    source_tag: str,
    full_w: int,
    full_h: int,
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[dict[str, Any]]:
    """Convert SAHI PredictionResult into detection records with full-image masks & boxes."""
    records: list[dict[str, Any]] = []
    if sahi_res is None or not getattr(sahi_res, "object_prediction_list", None):
        return records

    for pred in sahi_res.object_prediction_list:
        cls_id = int(pred.category.id)
        cls_name = str(pred.category.name)
        conf = float(pred.score.value) if pred.score is not None else None

        full_mask = np.zeros((full_h, full_w), dtype=np.uint8)
        seg_mask = (
            getattr(pred.mask, "bool_mask", None)
            if getattr(pred, "mask", None) is not None
            else None
        )
        has_nonempty_mask = False

        if seg_mask is not None and np.any(seg_mask):
            mh, mw = seg_mask.shape[:2]
            y0 = max(0, offset_y)
            x0 = max(0, offset_x)
            y1 = min(full_h, offset_y + mh)
            x1 = min(full_w, offset_x + mw)
            if y1 > y0 and x1 > x0:
                full_mask[y0:y1, x0:x1] = seg_mask[0 : (y1 - y0), 0 : (x1 - x0)].astype(np.uint8)
            has_nonempty_mask = bool(np.any(full_mask > 0))

        bbox_xyxy = pred.bbox.to_xyxy() if getattr(pred, "bbox", None) is not None else None
        fallback_box = (
            (float(bbox_xyxy[0]), float(bbox_xyxy[1]), float(bbox_xyxy[2]), float(bbox_xyxy[3]))
            if bbox_xyxy is not None
            else None
        )

        rec = _build_record_from_mask_or_box(
            source_tag=source_tag,
            cls_id=cls_id,
            cls_name=cls_name,
            conf=conf,
            full_mask=full_mask,
            has_nonempty_mask=has_nonempty_mask,
            fallback_bbox=fallback_box,
            full_w=full_w,
            full_h=full_h,
            offset_x=offset_x,
            offset_y=offset_y,
        )
        if rec is not None:
            records.append(rec)

    return records


def run_downstream_on_region(
    *,
    region_bgr: np.ndarray,
    mode_str: str,
    full_w: int,
    full_h: int,
    offset_x: int,
    offset_y: int,
    scale_val: float | None,
    unit_label: str | None,
    config: PipelineConfig,
    sahi_colonies_model: Any,
    disk_diffusion_model: Any,
) -> list[dict[str, Any]]:
    """Run agar_dilution (SAHI + colonies model) or agar_diffusion on an image region."""
    if mode_str == "agar_dilution":
        region_rgb = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2RGB)
        sahi_res = get_sliced_prediction(
            image=region_rgb,
            detection_model=sahi_colonies_model,
            slice_height=config.slice_height,
            slice_width=config.slice_width,
            overlap_height_ratio=config.overlap_height_ratio,
            overlap_width_ratio=config.overlap_width_ratio,
            postprocess_type=config.sahi_postprocess_type,
            postprocess_match_metric=config.sahi_postprocess_match_metric,
            postprocess_match_threshold=config.sahi_postprocess_match_threshold,
            verbose=0,
        )
        dets = parse_sahi_detections(
            sahi_res=sahi_res,
            source_tag="colonies_sahi",
            full_w=full_w,
            full_h=full_h,
            offset_x=offset_x,
            offset_y=offset_y,
        )
    elif mode_str == "agar_diffusion":
        diff_res = disk_diffusion_model.predict(
            source=region_bgr,
            conf=config.target_conf,
            iou=config.iou_threshold,
            imgsz=config.img_size,
            verbose=False,
        )[0]
        dets = parse_ultralytics_detections(
            res=diff_res,
            source_tag="disk_diffusion",
            full_w=full_w,
            full_h=full_h,
            offset_x=offset_x,
            offset_y=offset_y,
        )
    else:
        raise ValueError(f"Unsupported mode '{mode_str}'.")

    for det in dets:
        if scale_val is not None and unit_label is not None:
            det["diam_display"] = f"{det['diameter_px'] * scale_val:.2f}{unit_label}"
        else:
            det["diam_display"] = f"{det['diameter_px']:.1f}px"

    return dets
