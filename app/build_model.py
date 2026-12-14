"""Train the demo app's built-in model with the pipeline's own recipe, and export what the app needs.

It reuses the project's code rather than copying it: the features (src/ml/features.py), the data
checks and the time split (src/ml/preprocess.py), the XGBoost settings (src/pipeline/pipeline.py)
and the threshold rule and metrics (src/ml/evaluate.py). It runs on your machine in a minute or
two, and writes a small folder (app/model/, about 3 MB) that you commit, so the published app
works without AWS.

    python -m app.build_model --file data/creditcard.csv      # make demo-model
    python -m app.build_model --generate                      # synthetic data, for trying it out
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
for path in (ROOT, os.path.join(ROOT, "src", "ml")):
    if path not in sys.path:
        sys.path.insert(0, path)

import xgboost as xgb  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

import evaluate  # noqa: E402
import features as F  # noqa: E402
import preprocess  # noqa: E402
from src.pipeline.hyperparameters import DEFAULT_HYPERPARAMETERS  # noqa: E402

TRAIN_RATIO, VAL_RATIO = 0.70, 0.15
MAX_SAMPLE_FRAUDS = 60
SAMPLE_GENUINE = 240
TRAFFIC_ROWS = 1000
PR_CURVE_POINTS = 300
DEFAULT_OUT = os.path.join(ROOT, "app", "model")


def default_hyperparameters() -> dict:
    """The pipeline's XGBoost settings (imported, so the demo can never drift from the pipeline)."""
    return dict(DEFAULT_HYPERPARAMETERS)


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raw_frame(X: np.ndarray, y: np.ndarray, times: np.ndarray) -> pd.DataFrame:
    """Rebuild the raw columns from encoded rows: V1-V28 and Amount are kept as-is, Time is returned separately."""
    frame = pd.DataFrame(X[:, : len(F.PCA_COLUMNS)], columns=F.PCA_COLUMNS)
    frame.insert(0, "Time", times)
    frame["Amount"] = X[:, len(F.PCA_COLUMNS)]
    frame[F.LABEL_COLUMN] = y.astype(int)
    return frame


def pr_curve(y_true: np.ndarray, y_prob: np.ndarray, points: int = PR_CURVE_POINTS) -> list:
    """The precision-recall curve, thinned for the app but keeping every step where recall changes."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    precision, recall = precision[:-1], recall[:-1]  # the last point has no threshold
    steps = np.flatnonzero(np.diff(recall) != 0)
    keep = np.unique(np.concatenate([steps, steps + 1, np.linspace(0, len(thresholds) - 1, points).astype(int)]))
    keep = keep[keep < len(thresholds)]
    return [
        {
            "threshold": round(float(thresholds[i]), 6),
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
        }
        for i in keep
    ]


def build(df: pd.DataFrame, out_dir: str, source: dict, seed: int = 7) -> dict:
    checks = preprocess.dataset_checks(df, min_rows=1000)
    for check in checks:
        print(f"  {'PASS' if check['passed'] else 'FAIL'}  {check['check']:<26} {check['detail']}")
    if not all(c["passed"] for c in checks):
        raise SystemExit("Data checks failed: fix the data before building the demo model.")

    X, y, times, _, n_invalid = preprocess.clean_and_encode(df)
    n = len(y)
    b = int(n * (TRAIN_RATIO + VAL_RATIO))  # first test row, as in preprocess.split
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = preprocess.split(X, y, TRAIN_RATIO, VAL_RATIO, "time", 0)
    assert len(y_te) == n - b, "split sizes changed: update build_model.py"
    split_frauds = [int(part.sum()) for part in (y_tr, y_va, y_te)]
    if min(split_frauds) < preprocess.MIN_FRAUDS_PER_SPLIT:
        raise SystemExit(f"Too few frauds per split (train/validation/test = {split_frauds}).")

    params = default_hyperparameters()
    num_round = int(params.pop("num_round"))
    early_stopping = int(params.pop("early_stopping_rounds"))
    params["seed"] = seed
    dtrain, dval = xgb.DMatrix(X_tr, label=y_tr), xgb.DMatrix(X_va, label=y_va)
    print(f"Training XGBoost on {len(y_tr):,} transactions (up to {num_round} rounds)...")
    booster = xgb.train(
        params,
        dtrain,
        num_round,
        evals=[(dval, "validation")],
        early_stopping_rounds=early_stopping,
        verbose_eval=False,
    )
    best = int(booster.best_iteration)
    booster = booster[: best + 1]  # keep only the trees early stopping chose

    p_va = booster.predict(xgb.DMatrix(X_va))
    p_te = booster.predict(xgb.DMatrix(X_te))
    threshold = evaluate.best_f1_threshold(y_va, p_va)
    report = evaluate.compute_metrics(y_te, p_te, threshold)
    bcm = report["binary_classification_metrics"]
    metrics = {k: round(bcm[k]["value"], 4) for k in ("pr_auc", "auc", "precision", "recall", "f1", "accuracy")}

    baseline = F.build_profile(X.tolist())  # all rows, exactly like the pipeline's PreprocessData step
    baseline["positive_rate"] = float(y.mean())

    genuine = X_tr[y_tr == 0]
    medians = {name: round(float(v), 6) for name, v in zip(F.FEATURE_NAMES, np.median(genuine, axis=0))}

    raw = raw_frame(X, y, times)
    rng = np.random.default_rng(seed)
    test_raw = raw.iloc[b:].reset_index(drop=True)
    fraud_idx = np.flatnonzero(test_raw[F.LABEL_COLUMN].to_numpy() == 1)
    genuine_idx = np.flatnonzero(test_raw[F.LABEL_COLUMN].to_numpy() == 0)
    fraud_pick = np.sort(rng.choice(fraud_idx, size=min(MAX_SAMPLE_FRAUDS, len(fraud_idx)), replace=False))
    genuine_pick = np.sort(rng.choice(genuine_idx, size=min(SAMPLE_GENUINE, len(genuine_idx)), replace=False))
    samples = pd.concat([test_raw.iloc[fraud_pick], test_raw.iloc[genuine_pick]], ignore_index=True)
    samples.insert(
        0,
        "sample_id",
        [f"F-{i + 1:03d}" for i in range(len(fraud_pick))] + [f"G-{i + 1:03d}" for i in range(len(genuine_pick))],
    )
    traffic = raw.iloc[np.sort(rng.choice(n, size=min(TRAFFIC_ROWS, n), replace=False))].reset_index(drop=True)

    os.makedirs(out_dir, exist_ok=True)
    booster.save_model(os.path.join(out_dir, "model.json"))
    with open(os.path.join(out_dir, "baseline_profile.json"), "w") as fh:
        json.dump(baseline, fh)
    samples.to_csv(os.path.join(out_dir, "samples.csv"), index=False, float_format="%.6g")
    traffic.to_csv(os.path.join(out_dir, "traffic.csv"), index=False, float_format="%.6g")
    pd.DataFrame({"y": y_te, "p": np.round(p_te, 6)}).to_csv(os.path.join(out_dir, "test_predictions.csv"), index=False)

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": source,
        "recipe": "Same features, data checks, time split, XGBoost settings and threshold rule as the "
        "SageMaker pipeline, trained locally by app/build_model.py.",
        "feature_names": F.FEATURE_NAMES,
        "rows": {
            "input": int(len(df)),
            "after_cleaning": int(n),
            "invalid": int(n_invalid),
            "train": int(len(y_tr)),
            "validation": int(len(y_va)),
            "test": int(len(y_te)),
        },
        "frauds": {"train": int(y_tr.sum()), "validation": int(y_va.sum()), "test": int(y_te.sum())},
        "fraud_rate": round(float(y.mean()), 6),
        "hyperparameters": {**params, "num_round": num_round, "early_stopping_rounds": early_stopping},
        "best_iteration": best,
        "n_trees": best + 1,
        "xgboost_version": xgb.__version__,
        "decision_threshold": round(float(threshold), 6),
        "threshold_selection": report["threshold_selection"],
        "metrics": metrics,
        "confusion_matrix": bcm["confusion_matrix"],
        "pr_curve": pr_curve(y_te, p_te),
        "genuine_medians": medians,
    }
    with open(os.path.join(out_dir, "metadata.json"), "w") as fh:
        json.dump(metadata, fh, indent=2)
    return metadata


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--file", help="the Kaggle creditcard.csv (default: data/creditcard.csv)")
    source.add_argument("--generate", action="store_true", help="use synthetic transactions instead")
    parser.add_argument("--rows", type=int, default=200_000, help="synthetic rows (with --generate)")
    parser.add_argument("--out", default=DEFAULT_OUT, help="output folder (default: app/model)")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    if args.generate:
        from scripts.generate_data import generate

        df = generate(args.rows, seed=args.seed, fraud_rate=0.0025)
        info = {"type": "synthetic", "rows": int(len(df)), "note": "not the real dataset; for trying the app only"}
    else:
        path = args.file or os.path.join(ROOT, "data", "creditcard.csv")
        if not os.path.exists(path):
            print(f"{path} not found. Download the dataset (guide Step 3.2) or use --generate.", file=sys.stderr)
            return 1
        df = pd.read_csv(path)
        info = {
            "type": "file",
            "name": os.path.basename(path),
            "sha256": file_sha256(path),
            "rows": int(len(df)),
            "frauds": int(pd.to_numeric(df[F.LABEL_COLUMN], errors="coerce").sum()),
        }

    print(f"Building the demo model from {info['type']} data ({info['rows']:,} rows)")
    meta = build(df, args.out, info, seed=args.seed)
    m, cm = meta["metrics"], meta["confusion_matrix"]
    print(f"\nTest split: {meta['frauds']['test']} frauds in {meta['rows']['test']:,} transactions")
    print(
        f"  PR-AUC {m['pr_auc']:.4f}   ROC-AUC {m['auc']:.4f}   precision {m['precision']:.4f}   "
        f"recall {m['recall']:.4f}"
    )
    print(
        f"  caught {cm['1']['1']} of {cm['1']['0'] + cm['1']['1']} frauds, "
        f"{cm['0']['1']} genuine transactions flagged, threshold {meta['decision_threshold']:.4f}"
    )
    print(f"\nWrote {args.out}/ ({meta['n_trees']} trees). Start the app with: make app")
    return 0


if __name__ == "__main__":
    sys.exit(main())
