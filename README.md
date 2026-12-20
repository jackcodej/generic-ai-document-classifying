# generic-ai-document-classifying

A small, swappable document-classification pipeline:

```
ingest  ->  extract (OCR)  ->  featurize (TF-IDF)  ->  classify (LogReg)  ->  evaluate  ->  predict
```

Built against the [Kaggle Document Classification Dataset](https://www.kaggle.com/datasets/ritvik1909/document-classification-dataset)
(3 classes from RVL-CDIP: `email`, `resume`, `scientific_publication`), but works with any
`dataset/<class_name>/<image files>` folder.

## Setup

Python 3.10 or newer is required; the project is tested with Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e "."
python -m pip install -r requirements-dev.txt
# Tesseract OCR engine (system package):
#   macOS:  brew install tesseract
#   Ubuntu: sudo apt install tesseract-ocr
```

## Usage

The dataset is downloaded from Kaggle automatically (see below), so there is nothing to unzip:

```bash
docclf ingest                    # downloads the Kaggle dataset (cached), shows split counts
docclf train                     # OCR + train + evaluate -> artifacts/
docclf train --refresh           # force a fresh download of the latest dataset version
docclf train path/to/folder      # or use your own <class>/<images> folder instead
docclf predict some_scan.png     # {"label": ..., "confidence": ..., "needs_review": ...}
pytest                           # fast synthetic tests (no network)
RUN_INTEGRATION=1 pytest         # also downloads the real dataset from Kaggle
```

`train` writes to `artifacts/`: `model.joblib`, `model_metadata.json`, `manifest.csv`,
`confusion_matrix.png`, and `errors.csv` (the misclassified test docs: start your debugging there).
OCR output is cached in `.ocr_cache/` by default, so only the first run is slow. Set
`DOCCLF_OCR_CACHE=/path/to/cache` to change it.

## Where the data lives

Nothing is stored in the repo. [`kagglehub`](https://github.com/Kaggle/kagglehub) downloads the
dataset into its own cache (`~/.cache/kagglehub` by default), and later runs reuse that copy
instead of downloading again. Use `--refresh` to pull the latest version, set `KAGGLEHUB_CACHE`
to move the cache elsewhere, or delete the cache folder to reclaim the disk space.

## Design notes

- **Stage per module** (`ingest.py`, `extract.py`, `model.py`) so any stage can be replaced independently.
- **Low-confidence handling**: `predict` returns `needs_review: true` below a threshold (default 0.6) or when OCR finds no text.
- **Evaluation**: stratified 80/20 split, plus k-fold CV on the train portion. The dataset is small (~55 docs/class), so treat numbers as noisy.

## Development

```bash
ruff check .
pytest -q
```

The smoke test skips automatically when the Tesseract binary is unavailable.

## Limitations

- A held-out 80/20 split is noisy for a small dataset; repeated stratified CV is preferable as the headline result.
- The saved model is trained on the training split only. Retrain on all available documents once evaluation is complete.
- The three-class model cannot represent unseen document types. Treat low-confidence or unknown documents as review cases.
- Near-duplicate documents should be grouped or hashed before splitting to avoid optimistic results.

## Ideas for next steps

- Add a vision model on the page image (layout is a strong signal: CVs and emails look very different) and ensemble with the text model.
- Swap TF-IDF for sentence embeddings.
- Try the full RVL-CDIP (16 classes) to see where the text-only baseline breaks down.
- Wrap `predict` in a FastAPI endpoint.
