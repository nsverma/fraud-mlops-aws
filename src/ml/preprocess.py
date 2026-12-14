"""SageMaker Processing step: validate -> clean -> encode -> split by time -> baseline.

Runs inside the SageMaker scikit-learn container (``FrameworkProcessor``) with
``features.py`` shipped next to it, and locally for tests:

    python src/ml/preprocess.py --base-dir /tmp/work

Directory contract (relative to ``--base-dir``, default ``/opt/ml/processing``):

    input/        raw CSV file(s) + optional _manifest.json   (ProcessingInput)
    train/        train.csv        label first, no header     (ProcessingOutput)
    validation/   validation.csv   label first, no header
    test/         test.csv         label first, no header
    baseline/     baseline_profile.json  (reference feature distribution for drift checks)
    reports/      validation_report.json, data_manifest.json

The split is by TIME by default: the model trains on the earliest 70% of
transactions and is tested on the latest 15%, the way it will be used. A random
split would let it learn from transactions that happen after the ones it is
tested on, which flatters fraud models.

The job FAILS (non-zero exit) when the data breaks a hard quality rule, which
stops the SageMaker Pipeline before any compute is spent on training.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F  # noqa: E402  (shared module shipped alongside this script)

# Hard data-quality thresholds. Breaking any of these fails the pipeline.
MAX_MISSING_RATE = 0.01
MAX_DUPLICATE_RATE = 0.01
MAX_INVALID_ROW_RATE = 0.01
FRAUD_RATE_RANGE = (0.0005, 0.05)
MIN_FRAUDS_PER_SPLIT = 10


class DataValidationError(Exception):
    """Raised when the dataset fails a hard quality check."""


def _check(name: str, passed: bool, detail: str) -> Dict[str, Any]:
    return {"check": name, "passed": bool(passed), "detail": detail}


def dataset_checks(df: pd.DataFrame, min_rows: int) -> List[Dict[str, Any]]:
    """Dataset-level checks: the "unit tests for data"."""
    required = F.RAW_FEATURE_COLUMNS + [F.LABEL_COLUMN]
    missing_cols = [c for c in required if c not in df.columns]
    checks = [_check("required_columns_present", not missing_cols, f"missing: {missing_cols}")]
    if missing_cols:
        return checks

    checks.append(_check("minimum_row_count", len(df) >= min_rows, f"{len(df)} rows (min {min_rows})"))

    missing_rates = df[F.RAW_FEATURE_COLUMNS].isna().mean()
    worst = missing_rates.idxmax()
    checks.append(
        _check(
            "missing_rate",
            float(missing_rates.max()) <= MAX_MISSING_RATE,
            f"worst column {worst}: {missing_rates.max():.3%} (max {MAX_MISSING_RATE:.0%})",
        )
    )

    labels = pd.to_numeric(df[F.LABEL_COLUMN], errors="coerce")
    bad_labels = int((~labels.isin([0, 1])).sum())
    checks.append(_check("label_is_binary", bad_labels == 0, f"{bad_labels} rows with Class not in {{0,1}}"))

    fraud_rate = float(labels[labels.isin([0, 1])].mean()) if len(labels) else 0.0
    low, high = FRAUD_RATE_RANGE
    checks.append(
        _check(
            "fraud_rate_in_range",
            low <= fraud_rate <= high,
            f"{fraud_rate:.3%} (expected {low:.2%}-{high:.0%})",
        )
    )

    dup_rate = float(df.duplicated().mean())
    checks.append(
        _check("duplicate_row_rate", dup_rate <= MAX_DUPLICATE_RATE, f"{dup_rate:.3%} (max {MAX_DUPLICATE_RATE:.0%})")
    )
    return checks


def clean_and_encode(df: pd.DataFrame):
    """Drop exact duplicates, validate each row, encode. Rows stay in time order.

    Returns (X, y, times, invalid_examples, n_invalid).
    """
    df = df.drop_duplicates().sort_values("Time", kind="stable")
    labels = pd.to_numeric(df[F.LABEL_COLUMN], errors="coerce").tolist()
    cols = F.RAW_FEATURE_COLUMNS

    X: List[List[float]] = []
    y: List[int] = []
    times: List[float] = []
    invalid_examples: List[Dict[str, Any]] = []
    n_invalid = 0
    for values, label in zip(df[cols].itertuples(index=False, name=None), labels):
        rec = F.normalize_record(dict(zip(cols, values)))
        errors = F.validate_record(rec)
        if label not in (0, 1):
            errors.append(f"Class: {label!r} not in {{0,1}}")
        if errors:
            n_invalid += 1
            if len(invalid_examples) < 20:
                invalid_examples.append({"errors": errors})
            continue
        X.append(F.encode_record(rec))
        y.append(int(label))
        times.append(float(rec["Time"]))
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int), np.asarray(times), invalid_examples, n_invalid


def split(X, y, train_ratio: float, val_ratio: float, method: str, random_state: int):
    """Split into train/validation/test, by time (rows already sorted) or stratified at random."""
    if method == "time":
        n = len(y)
        a, b = int(n * train_ratio), int(n * (train_ratio + val_ratio))
        return (X[:a], y[:a]), (X[a:b], y[a:b]), (X[b:], y[b:])
    test_ratio = 1.0 - train_ratio - val_ratio
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, train_size=train_ratio, stratify=y, random_state=random_state)
    X_va, X_te, y_va, y_te = train_test_split(
        X_rest, y_rest, test_size=test_ratio / (test_ratio + val_ratio), stratify=y_rest, random_state=random_state
    )
    return (X_tr, y_tr), (X_va, y_va), (X_te, y_te)


def write_split(path: str, X: np.ndarray, y: np.ndarray) -> None:
    """Label-first, header-less CSV: the format built-in XGBoost expects."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frame = pd.DataFrame(np.column_stack([y, X]))
    frame[0] = frame[0].astype(int)
    frame.to_csv(path, header=False, index=False, float_format="%.6g")


def sha256_of(paths: List[str]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def run(base_dir: str, train_ratio: float, val_ratio: float, method: str, random_state: int, min_rows: int):
    input_dir = os.path.join(base_dir, "input")
    csv_paths = sorted(glob.glob(os.path.join(input_dir, "**", "*.csv"), recursive=True))
    if not csv_paths:
        raise DataValidationError(f"no CSV files found under {input_dir}")
    print(f"Reading {len(csv_paths)} file(s): {csv_paths}")
    df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns")

    report: Dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_files": [os.path.relpath(p, input_dir) for p in csv_paths],
        "rows_in": int(len(df)),
        "checks": dataset_checks(df, min_rows),
    }
    splits = None
    if all(c["passed"] for c in report["checks"]):
        X, y, _, invalid_examples, n_invalid = clean_and_encode(df)
        invalid_rate = n_invalid / max(len(df), 1)
        report["checks"].append(
            _check(
                "invalid_row_rate",
                invalid_rate <= MAX_INVALID_ROW_RATE,
                f"{n_invalid} invalid rows ({invalid_rate:.3%}, max {MAX_INVALID_ROW_RATE:.0%})",
            )
        )
        report["invalid_examples"] = invalid_examples
        report["rows_out"] = int(len(y))
        if report["checks"][-1]["passed"]:
            splits = split(X, y, train_ratio, val_ratio, method, random_state)
            counts = [int(s[1].sum()) for s in splits]
            report["checks"].append(
                _check(
                    "frauds_per_split",
                    min(counts) >= MIN_FRAUDS_PER_SPLIT,
                    f"train/validation/test frauds = {counts} (min {MIN_FRAUDS_PER_SPLIT} each)",
                )
            )

    reports_dir = os.path.join(base_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    report["passed"] = all(c["passed"] for c in report["checks"])
    with open(os.path.join(reports_dir, "validation_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise DataValidationError(f"data validation failed: {[c for c in report['checks'] if not c['passed']]}")

    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = splits
    write_split(os.path.join(base_dir, "train", "train.csv"), X_tr, y_tr)
    write_split(os.path.join(base_dir, "validation", "validation.csv"), X_va, y_va)
    write_split(os.path.join(base_dir, "test", "test.csv"), X_te, y_te)

    # Reference distribution for the drift monitor: ALL cleaned rows of this data
    # version. With a time split, the training slice alone covers only part of the
    # day/night cycle and would make the hour-of-day features look drifted.
    X_all = np.vstack([X_tr, X_va, X_te])
    y_all = np.concatenate([y_tr, y_va, y_te])
    profile = F.build_profile(X_all.tolist())
    profile["feature_names"] = F.FEATURE_NAMES
    profile["positive_rate"] = float(y_all.mean())
    os.makedirs(os.path.join(base_dir, "baseline"), exist_ok=True)
    with open(os.path.join(base_dir, "baseline", "baseline_profile.json"), "w") as fh:
        json.dump(profile, fh, indent=2)

    source_manifest = {}
    manifest_path = os.path.join(input_dir, "_manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path) as fh:
            source_manifest = json.load(fh)
    manifest = {
        "created_at": report["created_at"],
        "input_sha256": sha256_of(csv_paths),
        "source_manifest": source_manifest,
        "split_method": method,
        "rows": {"train": int(len(y_tr)), "validation": int(len(y_va)), "test": int(len(y_te))},
        "frauds": {"train": int(y_tr.sum()), "validation": int(y_va.sum()), "test": int(y_te.sum())},
        "feature_names": F.FEATURE_NAMES,
        "label": F.LABEL_COLUMN,
    }
    with open(os.path.join(reports_dir, "data_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Wrote splits: rows={manifest['rows']} frauds={manifest['frauds']}")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-dir", default="/opt/ml/processing")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--split", choices=["time", "random"], default="time")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-rows", type=int, default=1000)
    args = parser.parse_args(argv)
    try:
        run(args.base_dir, args.train_ratio, args.val_ratio, args.split, args.random_state, args.min_rows)
    except DataValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
