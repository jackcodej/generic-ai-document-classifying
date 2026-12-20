"""Stage 2 - Extract: OCR each page image to text, with an on-disk cache."""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytesseract
from PIL import Image, ImageOps

CACHE_DIR = Path(os.getenv("DOCCLF_OCR_CACHE", ".ocr_cache"))


def _cache_path(image_path: Path) -> Path:
    # key on path + size + mtime so edited files get re-OCR'd
    st = image_path.stat()
    key = f"{image_path.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    return CACHE_DIR / (hashlib.sha1(key.encode()).hexdigest() + ".txt")


def ocr_image(path: str | Path, use_cache: bool = True) -> str:
    path = Path(path)
    cache = _cache_path(path)
    if use_cache and cache.exists():
        return cache.read_text(encoding="utf-8")

    with Image.open(path) as im:
        im = ImageOps.autocontrast(im.convert("L"))
        text = pytesseract.image_to_string(im)

    if use_cache:
        CACHE_DIR.mkdir(exist_ok=True)
        cache.write_text(text, encoding="utf-8")
    return text


def ocr_many(paths, workers: int = 4) -> list[str]:
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    with ThreadPoolExecutor(max_workers=workers) as ex:  # tesseract runs as a subprocess
        return list(ex.map(ocr_image, paths))
