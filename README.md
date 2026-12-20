# generic-ai-document-classifying

A small, swappable document-classification pipeline:

```
ingest  ->  extract (OCR)  ->  featurize (TF-IDF)  ->  classify (LogReg)  ->  evaluate  ->  predict
```

Built against the [Kaggle Document Classification Dataset](https://www.kaggle.com/datasets/ritvik1909/document-classification-dataset)
(3 classes from RVL-CDIP: `email`, `resume`, `scientific_publication`), but works with any
`dataset/<class_name>/<image files>` folder.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Tesseract OCR engine (system package):
#   macOS:  brew install tesseract
#   Ubuntu: sudo apt install tesseract-ocr
```

## Usage

Download and unzip the Kaggle dataset to `data/dataset/` (gitignored), then:

```bash
python -m docclf ingest data/dataset          # validate files, show train/test split counts
python -m docclf train  data/dataset          # OCR + train + evaluate -> artifacts/
python -m docclf predict some_scan.png        # {"label": ..., "confidence": ..., "needs_review": ...}
pytest                                        # synthetic end-to-end smoke test
```

`train` writes to `artifacts/`: `model.joblib`, `manifest.csv`, `confusion_matrix.png`,
and `errors.csv` (the misclassified test docs: start your debugging there).
OCR output is cached in `.ocr_cache/`, so only the first run is slow.

## Design notes

- **Stage per module** (`ingest.py`, `extract.py`, `model.py`) so any stage can be replaced independently.
- **Low-confidence handling**: `predict` returns `needs_review: true` below a threshold (default 0.6) or when OCR finds no text.
- **Evaluation**: stratified 80/20 split, plus k-fold CV on the train portion. The dataset is small (~55 docs/class), so treat numbers as noisy.

## Ideas for next steps

- Add a vision model on the page image (layout is a strong signal: CVs and emails look very different) and ensemble with the text model.
- Swap TF-IDF for sentence embeddings.
- Try the full RVL-CDIP (16 classes) to see where the text-only baseline breaks down.
- Wrap `predict` in a FastAPI endpoint.
