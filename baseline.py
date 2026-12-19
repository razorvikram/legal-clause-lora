"""Classical baseline: TF-IDF (word 1-2 grams) + linear SVM, on the same train subset and
the full test set as the LoRA model, so the comparison is fair."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from clausefit.data import load_ledgar
from clausefit.metrics import classification_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-size", type=int, default=20000)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    train, _, test, _ = load_ledgar(args.train_size)
    t0 = time.time()
    clf = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000),
        LinearSVC(C=0.5, class_weight="balanced"),
    )
    clf.fit(train["text"], train["label"])
    m = classification_metrics(test["label"], clf.predict(test["text"]))
    res = {"model": "TF-IDF + LinearSVC", "train_examples": len(train), "test": m,
           "train_seconds": round(time.time() - t0, 1)}
    Path("artifacts").mkdir(exist_ok=True)
    Path(f"artifacts/baseline_n{args.train_size}.json").write_text(json.dumps(res, indent=2))
    print(res)
    if not args.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        mlflow.set_experiment("ledgar-lora")
        with mlflow.start_run(run_name=f"tfidf-svm-n{args.train_size}"):
            mlflow.log_params({"model": "tfidf+linearsvc", "train_size": len(train)})
            mlflow.log_metrics({f"test_{k}": v for k, v in m.items()})


if __name__ == "__main__":
    main()
