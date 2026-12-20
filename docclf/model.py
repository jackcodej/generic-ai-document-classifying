"""Stages 3-5 - Featurize, classify, evaluate."""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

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
    print("[eval] held-out test set:\n" + classification_report(test["label"], preds, zero_division=0))

    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(test["label"], preds, ax=ax, xticks_rotation=30)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)

    # misclassified docs are the most useful thing to look at next
    errs = test.assign(pred=preds)[lambda d: d.label != d.pred][["path", "label", "pred"]]
    errs.to_csv(out / "errors.csv", index=False)

    joblib.dump(pipe, out / "model.joblib")
    manifest.drop(columns="text").to_csv(out / "manifest.csv", index=False)
    return {"cv_mean": float(scores.mean()), "test_accuracy": report["accuracy"], "n_errors": len(errs)}


def predict(path: str | Path, model_path: str | Path = "artifacts/model.joblib",
            threshold: float = 0.6) -> dict:
    """Classify one document image. Low-confidence results are flagged for human review."""
    pipe = joblib.load(model_path)
    text = ocr_many([path])[0]
    if len(text.strip()) < 10:
        return {"path": str(path), "label": None, "confidence": 0.0, "needs_review": True,
                "reason": "no text extracted"}
    probs = pipe.predict_proba([text])[0]
    i = probs.argmax()
    conf = float(probs[i])
    return {"path": str(path), "label": str(pipe.classes_[i]), "confidence": round(conf, 3),
            "needs_review": conf < threshold}
