from __future__ import annotations

import importlib.util
import subprocess
import sys

REQUIRED_MODULES: dict[str, str] = {
    "ultralytics": "ultralytics",
    "huggingface_hub": "huggingface_hub",
    "cv2": "opencv-python",
    "pandas": "pandas",
    "numpy": "numpy",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "tifffile": "tifffile",
    "PIL": "pillow",
    "sahi": "sahi",
    "factor_analyzer": "factor_analyzer",
    "semopy": "semopy",
    "skbio": "scikit-bio",
}

OPTIONAL_MODULES: dict[str, str] = {
    "umap": "umap-learn",
}


def ensure_dependencies(
    extra_modules: dict[str, str] | None = None,
    *,
    include_optional: bool = False,
    quiet: bool = True,
) -> None:
    modules = {**REQUIRED_MODULES}
    if include_optional:
        modules.update(OPTIONAL_MODULES)
    if extra_modules:
        modules.update(extra_modules)

    missing = [pkg for mod, pkg in modules.items() if importlib.util.find_spec(mod) is None]
    if missing:
        cmd = [sys.executable, "-m", "pip", "install"]
        if quiet:
            cmd.append("-q")
        cmd.extend(missing)
        subprocess.run(cmd, check=True)
