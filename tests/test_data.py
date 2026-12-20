"""Dataset-fetching tests. Unit tests mock kagglehub; integration test hits Kaggle."""
import os

import pytest
from PIL import Image

from docclf import data
from docclf.cli import main


def _make_images(root, classes=("email", "resume"), n=2):
    for class_name in classes:
        (root / class_name).mkdir(parents=True)
        for i in range(n):
            Image.new("L", (20, 20), 255).save(root / class_name / f"doc_{i}.png")


def test_resolve_finds_nested_class_root(tmp_path):
    _make_images(tmp_path / "wrapper" / "dataset")
    assert data.resolve_dataset_root(tmp_path) == tmp_path / "wrapper" / "dataset"


def test_resolve_raises_when_no_classes(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        data.resolve_dataset_root(tmp_path)


def test_fetch_dataset_uses_kagglehub(tmp_path, monkeypatch):
    _make_images(tmp_path / "dataset")
    calls = []

    def fake_download(handle, force_download=False):
        calls.append((handle, force_download))
        return str(tmp_path)

    monkeypatch.setattr("kagglehub.dataset_download", fake_download)
    assert data.fetch_dataset(refresh=True) == tmp_path / "dataset"
    assert calls == [(data.DEFAULT_DATASET, True)]


def test_cli_ingest_without_path_downloads(tmp_path, monkeypatch, capsys):
    _make_images(tmp_path / "dataset", n=3)
    monkeypatch.setattr(
        "kagglehub.dataset_download",
        lambda handle, force_download=False: str(tmp_path),
    )
    monkeypatch.chdir(tmp_path)
    main(["ingest"])
    assert "email" in capsys.readouterr().out


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="set RUN_INTEGRATION=1 to download from Kaggle",
)
def test_real_kaggle_download():
    from docclf.ingest import build_manifest

    manifest = build_manifest(data.fetch_dataset())
    assert {"email", "resume", "scientific_publication"} <= set(manifest.label)
