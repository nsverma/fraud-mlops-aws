"""SageMaker Processing step: pick a decision threshold, then evaluate on the test set.

Runs in the SageMaker XGBoost container (which ships xgboost, pandas and
scikit-learn) via ``ScriptProcessor(command=["python3"])``, and locally:

    python src/ml/evaluate.py --base-dir /tmp/work

Directory contract (relative to ``--base-dir``, default ``/opt/ml/processing``):

    model/model.tar.gz            training job output (contains ``xgboost-model``)
    validation/validation.csv     label first, no header (used ONLY to choose the threshold)
    test/test.csv                 label first, no header (used ONLY to report metrics)
    evaluation/evaluation.json    written here

Why PR-AUC: with 0.17% fraud, a model that flags nothing is 99.8% accurate and
ROC-AUC looks excellent for weak models. The area under the precision-recall
curve (average precision) is what the dataset's authors recommend, and it is
the metric the pipeline's quality gate reads:
``binary_classification_metrics.pr_auc.value``.

The decision threshold that maximises F1 on the validation split is stored in
``decision_threshold``; deployment copies it next to the model so the API flags
fraud at the threshold the model was evaluated with.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import tarfile

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def load_model(model_dir: str):
    """Extract model.tar.gz (if present) and load the XGBoost booster."""
    tar_path = os.path.join(model_dir, "model.tar.gz")
    if os.path.exists(tar_path):
        with tarfile.open(tar_path) as tar:
            try:
                tar.extractall(path=model_dir, filter="data")  # Python 3.12+: refuse unsafe paths
            except TypeError:  # older Python in the container has no filter argument
                tar.extractall(path=model_dir)
    model_path = os.path.join(model_dir, "xgboost-model")
    booster = xgb.Booster()
    try:
        booster.load_model(model_path)
    except Exception:  # older containers pickled the booster
        with open(model_path, "rb") as fh:
            booster = pickle.load(fh)
    return booster


def read_split(path: str):
    frame = pd.read_csv(path, header=None)
    return frame.iloc[:, 1:].to_numpy(), frame.iloc[:, 0].to_numpy().astype(int)


def best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Threshold that maximises F1 on the given data."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    def metric(value: float) -> dict:
        return {"value": float(value), "standard_deviation": "NaN"}

    return {
        "binary_classification_metrics": {
            "pr_auc": metric(average_precision_score(y_true, y_prob)),
            "auc": metric(roc_auc_score(y_true, y_prob)),
            "precision": metric(precision_score(y_true, y_pred, zero_division=0)),
            "recall": metric(recall_score(y_true, y_pred, zero_division=0)),
            "f1": metric(f1_score(y_true, y_pred, zero_division=0)),
            "accuracy": metric(accuracy_score(y_true, y_pred)),
            "confusion_matrix": {
                "0": {"0": int(tn), "1": int(fp)},
                "1": {"0": int(fn), "1": int(tp)},
            },
        },
        "decision_threshold": float(threshold),
        "threshold_selection": "maximum F1 on the validation split",
        "test_rows": int(len(y_true)),
        "test_frauds": int(y_true.sum()),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-dir", default="/opt/ml/processing")
    args = parser.parse_args(argv)

    booster = load_model(os.path.join(args.base_dir, "model"))
    X_val, y_val = read_split(os.path.join(args.base_dir, "validation", "validation.csv"))
    X_test, y_test = read_split(os.path.join(args.base_dir, "test", "test.csv"))

    threshold = best_f1_threshold(y_val, booster.predict(xgb.DMatrix(X_val)))
    report = compute_metrics(y_test, booster.predict(xgb.DMatrix(X_test)), threshold)
    report["validation_frauds"] = int(y_val.sum())

    out_dir = os.path.join(args.base_dir, "evaluation")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "evaluation.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
