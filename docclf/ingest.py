"""Stage 1 - Ingest: walk a folder-per-class dataset, validate files, make a split manifest."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except (OSError, SyntaxError):
        return False


def build_manifest(root: str | Path, test_size: float = 0.2, seed: int = 42) -> pd.DataFrame:
    """Expect root/<class_name>/<file>. Returns columns: path, label, split."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    rows, skipped = [], []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(class_dir.iterdir()):
            if f.suffix.lower() not in IMAGE_EXTS:
                continue
            if is_valid_image(f):
                rows.append({"path": str(f), "label": class_dir.name})
            else:
                skipped.append(str(f))

    if not rows:
        raise ValueError(f"No valid images found under {root}")
    if skipped:
        print(f"[ingest] skipped {len(skipped)} unreadable file(s): {skipped[:3]}...")

    df = pd.DataFrame(rows)
    _, test_idx = train_test_split(
        df.index, test_size=test_size, random_state=seed, stratify=df["label"]
    )
    df["split"] = "train"
    df.loc[test_idx, "split"] = "test"
    return df
