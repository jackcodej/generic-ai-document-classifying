"""Fetch the dataset from Kaggle on demand (kagglehub caches it, so repeat runs are free)."""
from __future__ import annotations

from pathlib import Path

from .ingest import IMAGE_EXTS

DEFAULT_DATASET = "ritvik1909/document-classification-dataset"


def _class_dirs(folder: Path) -> list[Path]:
    """Subfolders of `folder` that directly contain at least one image."""
    return [
        d
        for d in sorted(folder.iterdir())
        if d.is_dir() and any(f.suffix.lower() in IMAGE_EXTS for f in d.iterdir())
    ]


def resolve_dataset_root(path: str | Path, max_depth: int = 3) -> Path:
    """Find the folder that holds the `<class>/<images>` directories.

    Downloaded archives sometimes add a wrapper folder, so search downwards for the
    shallowest folder with two or more class directories.
    """
    path = Path(path)
    level = [path]
    for _ in range(max_depth + 1):
        for folder in level:
            if len(_class_dirs(folder)) >= 2:
                return folder
        level = [d for folder in level for d in sorted(folder.iterdir()) if d.is_dir()]
    raise FileNotFoundError(f"No '<class>/<images>' folders found under {path}")


def fetch_dataset(handle: str = DEFAULT_DATASET, refresh: bool = False) -> Path:
    """Download (or reuse the cached copy of) a Kaggle dataset and return its class root.

    kagglehub stores files in ~/.cache/kagglehub (override with KAGGLEHUB_CACHE).
    `refresh=True` forces a re-download of the latest version.
    """
    import kagglehub  # imported lazily so the rest of docclf works offline

    path = kagglehub.dataset_download(handle, force_download=refresh)
    print(f"[data] {handle} -> {path}")
    return resolve_dataset_root(path)
