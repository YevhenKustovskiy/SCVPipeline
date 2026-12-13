from __future__ import annotations

from dataclasses import dataclass, field
import gc
from pathlib import Path
import shutil
import zipfile
import cv2
import pandas as pd
from tqdm.auto import tqdm

from .deps import ensure_dependencies
from .hf_loader import DEFAULT_REPOS, load_model_bundle, load_yolo, resolve_hf_token
from .inference import parse_ultralytics_detections, run_downstream_on_region
from .metrics import build_detection_rows, export_detection_csvs
from .scale_metadata import extract_imagej_scale
from .viz import render_dish_visualizations

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass
class PipelineConfig:
    zip_path: str | Path
    results_dir: str | Path = "/content/results"
    extract_dir: str | Path = "/content/extracted_images"
    mode: str = "agar_dilution"  # "agar_dilution" | "agar_diffusion"
    petri_pad_px: int = 20
    petri_conf: float = 0.25
    target_conf: float = 0.25
    iou_threshold: float = 0.45
    img_size: int = 640
    slice_height: int = 640
    slice_width: int = 640
    overlap_height_ratio: float = 0.2
    overlap_width_ratio: float = 0.2
    sahi_postprocess_type: str = "GREEDYNMM"
    sahi_postprocess_match_metric: str = "IOS"
    sahi_postprocess_match_threshold: float = 0.5
    viz_kind: str = "class"  # "class" | "confidence" | "spatial" | "unique"
    show_labels: bool = True
    show_legend: bool = True
    viz_cmap: str = "viridis"
    show_progress: bool = True
    hf_token: str | None = None
    repos: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_REPOS))
    preferred_files: dict[str, str] = field(default_factory=dict)
    auto_install_deps: bool = True


@dataclass
class PipelineResult:
    results_dir: Path
    image_summaries: pd.DataFrame
    all_detections: pd.DataFrame


class BacterialPetriAnalysisPipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config
        if config.auto_install_deps:
            ensure_dependencies()

        token = resolve_hf_token(config.hf_token)
        weights = load_model_bundle(
            repos=config.repos,
            preferred_files=config.preferred_files,
            token=token,
        )
        self.petri_model = load_yolo(weights["petri_dish"])
        self.disk_diffusion_model = load_yolo(weights["disk_diffusion"])
        self.colonies_weights_path = weights["colonies"]
        self._sahi_colonies_model = None

    def _get_sahi_colonies_model(self):
        if self._sahi_colonies_model is None:
            import torch
            from sahi import AutoDetectionModel

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            self._sahi_colonies_model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics",
                model_path=str(self.colonies_weights_path),
                confidence_threshold=self.config.target_conf,
                device=device,
            )
        return self._sahi_colonies_model

    def _extract_images(self) -> list[Path]:
        zip_path = Path(self.config.zip_path)
        extract_dir = Path(self.config.extract_dir)
        if not zip_path.exists():
            raise FileNotFoundError(f"Zip file not found: {zip_path}")

        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        files = sorted(
            p for p in extract_dir.rglob("*")
            if p.is_file() and not p.name.startswith("._") and p.suffix.lower() in IMAGE_EXTS
        )
        if not files:
            raise ValueError(f"No valid images found inside {zip_path}")
        return files

    def _prepare_dish_crops(
        self,
        *,
        img_path: Path,
        img_bgr,
        petri_dets: list[dict],
        crops_dir: Path,
    ) -> list[tuple[str, Path, int, int, int | None]]:
        """Save each detected dish (or fallback full image) as a standalone image file."""
        full_h, full_w = img_bgr.shape[:2]
        crops_dir.mkdir(parents=True, exist_ok=True)
        extracted: list[tuple[str, Path, int, int, int | None]] = []

        if petri_dets:
            for dish_idx, dish in enumerate(petri_dets, start=1):
                x0 = max(0, dish["bbox_x1"] - self.config.petri_pad_px)
                y0 = max(0, dish["bbox_y1"] - self.config.petri_pad_px)
                x1 = min(full_w, dish["bbox_x2"] + self.config.petri_pad_px)
                y1 = min(full_h, dish["bbox_y2"] + self.config.petri_pad_px)
                if x1 <= x0 or y1 <= y0:
                    continue

                prefix = f"{img_path.stem}_dish{dish_idx}"
                crop_path = crops_dir / f"{prefix}.png"
                cv2.imwrite(str(crop_path), img_bgr[y0:y1, x0:x1])
                extracted.append((prefix, crop_path, x0, y0, dish_idx))
        else:
            prefix = f"{img_path.stem}_no_dish_fallback"
            crop_path = crops_dir / f"{prefix}.png"
            cv2.imwrite(str(crop_path), img_bgr)
            extracted.append((prefix, crop_path, 0, 0, None))

        return extracted

    @staticmethod
    def _shift_detections_to_full_image(
        dets: list[dict],
        *,
        offset_x: int,
        offset_y: int,
        dish_id: int | None,
    ) -> list[dict]:
        """Shift region-local detection coordinates back to the original image frame."""
        shifted: list[dict] = []
        for det in dets:
            item = dict(det)
            item["bbox_x1"] = int(item["bbox_x1"]) + offset_x
            item["bbox_y1"] = int(item["bbox_y1"]) + offset_y
            item["bbox_x2"] = int(item["bbox_x2"]) + offset_x
            item["bbox_y2"] = int(item["bbox_y2"]) + offset_y
            item["petri_dish_id"] = dish_id
            shifted.append(item)
        return shifted

    @staticmethod
    def _release_masks(dets: list[dict]) -> None:
        for det in dets:
            det.pop("mask", None)
            det.pop("mask_crop", None)

    def run(self) -> PipelineResult:
        mode = self.config.mode.strip().lower()
        if mode not in {"agar_dilution", "agar_diffusion"}:
            raise ValueError(f"Unsupported mode '{self.config.mode}'.")

        results_dir = Path(self.config.results_dir)
        crops_root_dir = Path(self.config.extract_dir) / "_dish_crops"
        results_dir.mkdir(parents=True, exist_ok=True)
        image_files = self._extract_images()

        all_rows: list[dict] = []
        summary_rows: list[dict] = []
        sahi_model = self._get_sahi_colonies_model() if mode == "agar_dilution" else None

        img_iter = tqdm(
            image_files,
            desc="Analyzing plates",
            unit="img",
            disable=not self.config.show_progress,
        )

        for img_path in img_iter:
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue

            full_h, full_w = img_bgr.shape[:2]
            img_out_dir = results_dir / img_path.stem
            img_out_dir.mkdir(parents=True, exist_ok=True)

            scale_val, unit_label, scale_note = extract_imagej_scale(img_path)

            petri_res = self.petri_model.predict(
                source=img_bgr,
                conf=self.config.petri_conf,
                iou=self.config.iou_threshold,
                imgsz=self.config.img_size,
                verbose=False,
            )[0]
            petri_dets = parse_ultralytics_detections(petri_res, "petri_dish", full_w, full_h)
            self._release_masks(petri_dets)

            dish_entries = self._prepare_dish_crops(
                img_path=img_path,
                img_bgr=img_bgr,
                petri_dets=petri_dets,
                crops_dir=crops_root_dir / img_path.stem,
            )
            # Release full source image before running per-dish downstream inference
            del img_bgr, petri_res
            gc.collect()

            all_target_summaries: list[dict] = []

            for prefix, crop_path, ox, oy, dish_id in dish_entries:
                crop_bgr = cv2.imread(str(crop_path))
                if crop_bgr is None:
                    continue
                crop_h, crop_w = crop_bgr.shape[:2]

                # Treat each saved dish crop as its own single-dish image (0, 0 offset)
                local_dets = run_downstream_on_region(
                    region_bgr=crop_bgr,
                    mode_str=mode,
                    full_w=crop_w,
                    full_h=crop_h,
                    offset_x=0,
                    offset_y=0,
                    scale_val=scale_val,
                    unit_label=unit_label,
                    config=self.config,
                    sahi_colonies_model=sahi_model,
                    disk_diffusion_model=self.disk_diffusion_model,
                )

                render_dish_visualizations(
                    crop_bgr,
                    0,
                    0,
                    local_dets,
                    img_out_dir,
                    prefix,
                    kind=self.config.viz_kind,
                    show_labels=self.config.show_labels,
                    show_legend=self.config.show_legend,
                    cmap=self.config.viz_cmap,
                )

                full_frame_dets = self._shift_detections_to_full_image(
                    local_dets,
                    offset_x=ox,
                    offset_y=oy,
                    dish_id=dish_id,
                )
                all_target_summaries.extend(full_frame_dets)

                self._release_masks(local_dets)
                self._release_masks(full_frame_dets)
                del local_dets, crop_bgr
                gc.collect()

            img_rows = build_detection_rows(
                image_name=img_path.name,
                mode=mode,
                petri_dets=petri_dets,
                target_dets=all_target_summaries,
                scale_val=scale_val,
                unit_label=unit_label,
                scale_note=scale_note,
            )
            export_detection_csvs(img_rows, img_out_dir)
            all_rows.extend(img_rows)

            summary_rows.append({
                "image": img_path.name,
                "mode": mode,
                "scale_source": scale_note,
                "petri_dishes": len(petri_dets),
                "target_objects": len(all_target_summaries),
                "output_dir": str(img_out_dir),
            })

            if self.config.show_progress:
                img_iter.set_postfix(
                    file=img_path.name[:24],
                    dishes=len(petri_dets),
                    targets=len(all_target_summaries),
                )

            del petri_dets, dish_entries, all_target_summaries, img_rows
            gc.collect()

        return PipelineResult(
            results_dir=results_dir,
            image_summaries=pd.DataFrame(summary_rows),
            all_detections=pd.DataFrame(all_rows),
        )
