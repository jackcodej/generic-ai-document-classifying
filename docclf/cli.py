"""Command line: python -m docclf {ingest,train,predict}"""
from __future__ import annotations

import argparse
import json
import os

from .data import DEFAULT_DATASET, fetch_dataset
from .ingest import build_manifest
from .model import Classifier, train_and_evaluate


def _dataset_arg(parser) -> None:
    parser.add_argument(
        "dataset",
        nargs="?",
        default=None,
        help=f"local folder of <class>/<images>; omit to download {DEFAULT_DATASET} from Kaggle",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="force re-download of the Kaggle dataset (ignore the local cache)",
    )


def _resolve_dataset(args):
    return args.dataset if args.dataset else fetch_dataset(refresh=args.refresh)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="docclf")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ingest", help="validate dataset folder and write manifest")
    _dataset_arg(a)
    a.add_argument("--out", default="artifacts/manifest.csv")

    t = sub.add_parser("train", help="OCR, train, evaluate, save model")
    _dataset_arg(t)
    t.add_argument("--out-dir", default="artifacts")

    r = sub.add_parser("predict", help="classify one or more document images")
    r.add_argument("files", nargs="+")
    r.add_argument("--model", default="artifacts/model.joblib")
    r.add_argument("--threshold", type=float, default=0.6)

    args = p.parse_args(argv)
    if args.cmd == "ingest":
        df = build_manifest(_resolve_dataset(args))
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        df.to_csv(args.out, index=False)
        print(df.groupby(["label", "split"]).size().unstack(fill_value=0))
    elif args.cmd == "train":
        res = train_and_evaluate(build_manifest(_resolve_dataset(args)), args.out_dir)
        print(json.dumps(res, indent=2))
    else:
        try:
            classifier = Classifier(args.model, args.threshold)
        except FileNotFoundError as exc:
            p.error(str(exc))
        for file in args.files:
            print(json.dumps(classifier.predict(file)))
