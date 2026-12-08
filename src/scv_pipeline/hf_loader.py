import os
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from ultralytics import YOLO

DEFAULT_REPOS = {
    "petri_dish": "EugeneScience/SCVPipelinePetriDish",
    "colonies": "EugeneScience/SCVPipelineBacterialColonies",
    "disk_diffusion": "EugeneScience/SCVAnnoToolDiskDiffusion",
}


def resolve_hf_token(explicit_token: str | None = None, secret_name: str = "HF_TOKEN") -> str | None:
    if explicit_token:
        return explicit_token
    try:
        from google.colab import userdata
        token = userdata.get(secret_name)
        if token:
            return token
    except Exception:
        pass
    return os.environ.get(secret_name)


def download_checkpoint(
    repo_id: str,
    preferred_filename: str | None = None,
    token: str | None = None,
) -> Path:
    api = HfApi(token=token)
    if preferred_filename:
        return Path(hf_hub_download(repo_id=repo_id, filename=preferred_filename, token=token))

    repo_files = api.list_repo_files(repo_id=repo_id, token=token)
    pt_files = [f for f in repo_files if f.endswith(".pt")]

    if not pt_files:
        local_dir = Path(snapshot_download(repo_id=repo_id, token=token))
        pt_files = [str(p.relative_to(local_dir)) for p in local_dir.rglob("*.pt")]
        if not pt_files:
            raise FileNotFoundError(f"No .pt weight files found in {repo_id}")
        return local_dir / sorted(pt_files)[0]

    for candidate in ("best.pt", "model.pt", "weights/best.pt"):
        if candidate in pt_files:
            chosen = candidate
            break
    else:
        chosen = sorted(pt_files)[0]

    return Path(hf_hub_download(repo_id=repo_id, filename=chosen, token=token))


def load_model_bundle(
    repos: dict[str, str] | None = None,
    preferred_files: dict[str, str] | None = None,
    token: str | None = None,
) -> dict[str, Path]:
    target_repos = {**DEFAULT_REPOS, **(repos or {})}
    prefs = preferred_files or {}
    return {
        key: download_checkpoint(repo_id, preferred_filename=prefs.get(key), token=token)
        for key, repo_id in target_repos.items()
    }


def load_yolo(weights_path: Path) -> YOLO:
    return YOLO(str(weights_path))
