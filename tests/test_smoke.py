"""End-to-end smoke test on synthetic text images (no Kaggle download needed)."""
import random
import shutil

import pytest
from PIL import Image, ImageDraw, ImageFont

from docclf.ingest import build_manifest
from docclf.model import predict, train_and_evaluate

pytest.importorskip("pytesseract")
pytestmark = pytest.mark.skipif(
    shutil.which("tesseract") is None,
    reason="Tesseract OCR binary is not installed",
)

VOCAB = {
    "email": (
        "From To Subject Sent Received Attachments Chris Seth Re Fwd regards meeting forwarded"
    ).split(),
    "resume": (
        "Curriculum Vitae Education Experience Skills Objective "
        "University Positions References degree"
    ).split(),
    "scientific_publication": (
        "Abstract Methods Results Experimental Figure Analysis measured samples Journal"
    ).split(),
}


def _make_page(path, words, rng):
    try:
        font = ImageFont.load_default(size=28)
    except TypeError:  # old Pillow
        font = ImageFont.load_default()
    im = Image.new("L", (900, 500), 255)
    d = ImageDraw.Draw(im)
    for line in range(8):
        d.text((30, 20 + line * 55), " ".join(rng.choices(words, k=7)), fill=0, font=font)
    im.save(path)


@pytest.fixture()
def dataset(tmp_path):
    rng = random.Random(0)
    for label, words in VOCAB.items():
        (tmp_path / "data" / label).mkdir(parents=True)
        for i in range(14):
            _make_page(tmp_path / "data" / label / f"doc_{i:03d}.png", words, rng)
    return tmp_path / "data"


def test_pipeline_end_to_end(dataset, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # keeps .ocr_cache out of the repo
    manifest = build_manifest(dataset)
    assert set(manifest.label) == set(VOCAB) and set(manifest.split) == {"train", "test"}

    res = train_and_evaluate(manifest, tmp_path / "artifacts")
    assert res["test_accuracy"] >= 0.8

    sample = manifest[manifest.label == "resume"].path.iloc[0]
    out = predict(sample, tmp_path / "artifacts" / "model.joblib")
    assert out["label"] == "resume"
