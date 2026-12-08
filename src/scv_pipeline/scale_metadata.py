import re
from pathlib import Path
from PIL import Image
import tifffile


def extract_imagej_scale(img_path: Path) -> tuple[float | None, str | None, str]:
    if img_path.suffix.lower() not in {".tif", ".tiff"}:
        return None, None, "non_tiff_raw_pixels"

    desc_text = ""
    try:
        with tifffile.TiffFile(str(img_path)) as tif:
            page = tif.pages[0]
            if page.imagej_metadata:
                ij = page.imagej_metadata
                spacing = ij.get("spacing")
                unit = ij.get("unit")
                if spacing is not None and float(spacing) > 0 and unit:
                    return float(spacing), str(unit).strip(), "imagej_metadata_spacing_unit"
            if "ImageDescription" in page.tags:
                val = page.tags["ImageDescription"].value
                desc_text = val.decode("utf-8", errors="ignore") if isinstance(val, bytes) else str(val)
    except Exception as exc:
        return None, None, f"tiff_read_warning_raw_pixels ({exc})"

    if not desc_text:
        try:
            with Image.open(img_path) as pil_img:
                raw_desc = pil_img.tag_v2.get(270, "")
                desc_text = raw_desc.decode("utf-8", errors="ignore") if isinstance(raw_desc, bytes) else str(raw_desc)
        except Exception:
            pass

    if desc_text:
        unit_match = re.search(r"^\s*unit\s*=\s*(.+?)\s*$", desc_text, flags=re.MULTILINE | re.IGNORECASE)
        px_size_match = re.search(
            r"^\s*(?:pixel_width|pixelWidth|spacing|scale)\s*=\s*([0-9.eE+-]+)\s*$",
            desc_text,
            flags=re.MULTILINE | re.IGNORECASE,
        )
        if unit_match and px_size_match:
            unit_clean = unit_match.group(1).strip().strip('"').strip("'")
            scale_val = float(px_size_match.group(1))
            if scale_val > 0 and unit_clean:
                return scale_val, unit_clean, "imagej_description_parsed"

    return None, None, "no_imagej_scale_raw_pixels"
