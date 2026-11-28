from __future__ import annotations

from pathlib import Path
from typing import Callable

MODEL_REGISTRY = {
    "realesrgan": {
        "repo_id": "mlx-community/Real-ESRGAN-general-x4v3",
        "filename": "model.safetensors",
        "fallback_filenames": ["weights.safetensors", "realesr-general-x4v3.safetensors"],
        "description": "Real-ESRGAN general x4v3 (SRVGGNetCompact, ~5MB, fast & crisp)",
    },
    "rife": {
        "repo_id": "mlx-community/RIFE-4.25",
        "filename": "model.safetensors",
        "fallback_filenames": ["rife425.safetensors", "flownet.safetensors"],
        "description": "Practical-RIFE v4.25 optical flow frame interpolation (~22MB)",
    },
}


def get_models_dir() -> Path:
    d = Path.home() / ".cache" / "cine-upscale" / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def find_local_weights(key: str) -> Path | None:
    model_dir = get_models_dir() / key
    if not model_dir.exists():
        return None
    for p in sorted(model_dir.rglob("*.safetensors")):
        if p.is_file() and p.stat().st_size > 1024:
            return p
    return None


def model_status() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for key, spec in MODEL_REGISTRY.items():
        path = find_local_weights(key)
        out[key] = {
            "repo_id": spec["repo_id"],
            "installed": path is not None,
            "path": str(path) if path else None,
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2) if path else 0.0,
        }
    return out


def download_models(
    which: str = "all", log_fn: Callable[[str], None] | None = None
) -> dict[str, dict]:
    from huggingface_hub import hf_hub_download, list_repo_files

    keys = list(MODEL_REGISTRY.keys()) if which == "all" else [which]
    results: dict[str, dict] = {}
    for key in keys:
        if key not in MODEL_REGISTRY:
            results[key] = {"ok": False, "error": f"Unknown model key: {key}"}
            continue
        spec = MODEL_REGISTRY[key]
        repo_id = spec["repo_id"]
        dest_dir = get_models_dir() / key
        dest_dir.mkdir(parents=True, exist_ok=True)

        if log_fn:
            log_fn(f"Checking Hugging Face repo {repo_id}...")
        try:
            files = list_repo_files(repo_id)
            safetensors_files = [f for f in files if f.endswith(".safetensors")]
            if not safetensors_files:
                results[key] = {
                    "ok": False,
                    "error": f"No .safetensors files found in {repo_id}",
                }
                continue
            target_file = safetensors_files[0]
            if log_fn:
                log_fn(f"Downloading {repo_id}/{target_file} ...")
            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=target_file,
                local_dir=str(dest_dir),
            )
            p = Path(local_path)
            if log_fn:
                log_fn(
                    f"Saved {key} -> {p} ({p.stat().st_size / (1024 * 1024):.2f} MB)"
                )
            results[key] = {
                "ok": True,
                "repo_id": repo_id,
                "path": str(p),
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
            }
        except Exception as exc:
            results[key] = {"ok": False, "repo_id": repo_id, "error": str(exc)}
    return results
