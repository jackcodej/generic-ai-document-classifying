"""Stages 3-5 - Featurize, classify, evaluate."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import sklearn

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from .extract import ocr_many


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, sublinear_tf=True, ngram_range=(1, 2),
                                  min_df=2, max_df=0.9)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def train_and_evaluate(manifest: pd.DataFrame, out_dir: str | Path = "artifacts") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    manifest = manifest.copy()
    print(f"[extract] OCR on {len(manifest)} documents (cached after first run)...")
    manifest["text"] = ocr_many(manifest["path"])
    empty = (manifest["text"].str.strip().str.len() < 10).sum()
    if empty:
        print(f"[extract] warning: {empty} document(s) produced almost no text")

    train = manifest[manifest.split == "train"]
    test = manifest[manifest.split == "test"]

    pipe = make_pipeline()
    n_splits = min(5, train["label"].value_counts().min())
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, train["text"], train["label"], cv=cv)
    print(f"[train] {n_splits}-fold CV accuracy: {scores.mean():.3f} +/- {scores.std():.3f}")

    pipe.fit(train["text"], train["label"])
    preds = pipe.predict(test["text"])
    report = classification_report(test["label"], preds, output_dict=True, zero_division=0)
    test_report = classification_report(test["label"], preds, zero_division=0)
    print("[eval] held-out test set:\n" + test_report)

    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(test["label"], preds, ax=ax, xticks_rotation=30)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)

    # misclassified docs are the most useful thing to look at next
    errs = test.assign(pred=preds)[lambda d: d.label != d.pred][["path", "label", "pred"]]
    errs.to_csv(out / "errors.csv", index=False)

    joblib.dump(pipe, out / "model.joblib")
    manifest.drop(columns="text").to_csv(out / "manifest.csv", index=False)
    result = {
        "cv_mean": float(scores.mean()),
        "test_accuracy": report["accuracy"],
        "n_errors": len(errs),
    }
    metadata = {
        "sklearn_version": sklearn.__version__,
        "class_labels": sorted(pipe.classes_.tolist()),
        "training_date": datetime.now(timezone.utc).isoformat(),
        "n_train": len(train),
        "n_test": len(test),
        **result,
    }
    (out / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return result


class Classifier:
    """Load a trained pipeline once and reuse it for multiple documents."""

    def __init__(self, model_path: str | Path = "artifacts/model.joblib", threshold: float = 0.6):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}. Run 'python -m docclf train <dataset>' first."
            )
        self.pipe = joblib.load(self.model_path)
        self.threshold = threshold

    def predict(self, path: str | Path) -> dict:
        """Classify one document image. Low-confidence results are flagged for human review."""
        text = ocr_many([path])[0]
        if len(text.strip()) < 10:
            return {
                "path": str(path),
                "label": None,
                "confidence": 0.0,
                "needs_review": True,
                "reason": "no text extracted",
            }
        probs = self.pipe.predict_proba([text])[0]
        i = probs.argmax()
        confidence = float(probs[i])
        return {
            "path": str(path),
            "label": str(self.pipe.classes_[i]),
            "confidence": round(confidence, 3),
            "needs_review": confidence < self.threshold,
        }


def predict(path: str | Path, model_path: str | Path = "artifacts/model.joblib",
            threshold: float = 0.6) -> dict:
    """Compatibility wrapper that loads and uses one classifier for a single document."""
    return Classifier(model_path, threshold).predict(path)
