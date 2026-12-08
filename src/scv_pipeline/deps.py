import importlib.util
import subprocess
import sys

REQUIRED_MODULES = {
    "ultralytics": "ultralytics",
    "huggingface_hub": "huggingface_hub",
    "cv2": "opencv-python",
    "pandas": "pandas",
    "numpy": "numpy",
    "tifffile": "tifffile",
    "PIL": "pillow",
    "sahi": "sahi",
}


def ensure_dependencies(extra_modules: dict[str, str] | None = None, quiet: bool = True) -> None:
    modules = {**REQUIRED_MODULES, **(extra_modules or {})}
    missing = [pkg for mod, pkg in modules.items() if importlib.util.find_spec(mod) is None]
    if missing:
        cmd = [sys.executable, "-m", "pip", "install"]
        if quiet:
            cmd.append("-q")
        cmd.extend(missing)
        subprocess.run(cmd, check=True)
