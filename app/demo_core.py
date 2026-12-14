"""The demo app's logic, kept apart from the Streamlit page code so it can be tested.

Two scoring engines with the same output shape:

* the built-in model (app/model/, made by app/build_model.py): always available, no AWS needed;
* the live AWS API (the fraud-mlops-api-<stage> Lambda): used when this machine is signed in to AWS
  and the serving stack is deployed.

Every transaction goes through src/ml/features.py, the same code the pipeline and the Lambda use.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
for _path in (ROOT, os.path.join(ROOT, "src", "ml")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import features as F  # noqa: E402

DEFAULT_MODEL_DIR = os.path.join(ROOT, "app", "model")
ALARM_SHARE = 0.2  # the drift alarm fires when 20% of the 31 features (7 or more) have drifted
LIVE_BATCH = 100  # the API accepts up to 100 transactions per call
STAGES = ("prod", "staging")

# Friendly names for explanations. hour_sin and hour_cos are shown together as "Hour of day".
HOUR_FEATURES = ("hour_sin", "hour_cos")


@dataclass
class DemoModel:
    booster: xgb.Booster
    metadata: Dict[str, Any]
    baseline: Dict[str, Any]
    samples: pd.DataFrame
    traffic: pd.DataFrame
    test_y: np.ndarray
    test_p: np.ndarray

    @property
    def threshold(self) -> float:
        return float(self.metadata["decision_threshold"])

    @property
    def is_synthetic(self) -> bool:
        return self.metadata.get("data_source", {}).get("type") != "file"


def load_model(model_dir: Optional[str] = None) -> DemoModel:
    """Load the files written by app/build_model.py (from DEMO_MODEL_DIR if set, else app/model/)."""
    model_dir = model_dir or os.environ.get("DEMO_MODEL_DIR") or DEFAULT_MODEL_DIR
    needed = [
        "model.json",
        "metadata.json",
        "baseline_profile.json",
        "samples.csv",
        "traffic.csv",
        "test_predictions.csv",
    ]
    missing = [name for name in needed if not os.path.exists(os.path.join(model_dir, name))]
    if missing:
        raise FileNotFoundError(
            f"The demo model is missing from {model_dir} ({', '.join(missing)}). "
            "Build it with `make demo-model` (uses data/creditcard.csv)."
        )
    booster = xgb.Booster()
    booster.load_model(os.path.join(model_dir, "model.json"))
    with open(os.path.join(model_dir, "metadata.json")) as fh:
        metadata = json.load(fh)
    with open(os.path.join(model_dir, "baseline_profile.json")) as fh:
        baseline = json.load(fh)
    preds = pd.read_csv(os.path.join(model_dir, "test_predictions.csv"))
    return DemoModel(
        booster=booster,
        metadata=metadata,
        baseline=baseline,
        samples=pd.read_csv(os.path.join(model_dir, "samples.csv")),
        traffic=pd.read_csv(os.path.join(model_dir, "traffic.csv")),
        test_y=preds["y"].to_numpy().astype(int),
        test_p=preds["p"].to_numpy().astype(float),
    )


# ---------------------------------------------------------------------------- transactions


def row_to_transaction(row: Dict[str, Any] | pd.Series) -> Dict[str, Any]:
    """The 30 raw fields of a dataset row, as the API expects them (label and extras dropped)."""
    row = dict(row)
    return {col: row.get(col) for col in F.RAW_FEATURE_COLUMNS}


def frame_to_transactions(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Rows of a CSV as API transactions. Column names may use any letter case."""
    records = df.astype(object).where(df.notna(), None).to_dict(orient="records")
    out = []
    for i, rec in enumerate(records):
        txn = {k: v for k, v in rec.items() if F._CANONICAL.get(str(k).strip().lower())}
        txn["transaction_id"] = str(rec.get("transaction_id") or rec.get("sample_id") or f"row-{i + 1}")
        out.append(txn)
    return out


def hour_of_day(time_seconds: float) -> str:
    hours = (float(time_seconds) % F.SECONDS_PER_DAY) / 3600.0
    return f"{int(hours):02d}:{int(round((hours % 1) * 60)) % 60:02d}"


def sample_label(row: pd.Series) -> str:
    actual = "fraud" if int(row[F.LABEL_COLUMN]) == 1 else "genuine"
    return f"{row['sample_id']} · actual {actual} · €{float(row['Amount']):,.2f} at {hour_of_day(row['Time'])}"


# ---------------------------------------------------------------------------- scoring


def _encode(transactions: Sequence[Dict[str, Any]]):
    vectors, errors = [], []
    for txn in transactions:
        rec = F.normalize_record(txn)
        problems = F.validate_record(rec)
        errors.append("; ".join(problems) if problems else None)
        vectors.append(F.encode_record(rec) if not problems else None)
    return vectors, errors


def score_builtin(model: DemoModel, transactions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Score with the built-in model. Same fields as the live API's predictions, plus an error per row."""
    vectors, errors = _encode(transactions)
    valid = [i for i, v in enumerate(vectors) if v is not None]
    probs: Dict[int, float] = {}
    if valid:
        scores = model.booster.predict(xgb.DMatrix(np.asarray([vectors[i] for i in valid], dtype=float)))
        probs = {i: float(p) for i, p in zip(valid, scores)}
    results = []
    for i, txn in enumerate(transactions):
        p = probs.get(i)
        results.append(
            {
                "index": i,
                "transaction_id": txn.get("transaction_id"),
                "fraud_probability": None if p is None else round(p, 6),
                "is_fraud": None if p is None else bool(p >= model.threshold),
                "error": errors[i],
            }
        )
    return results


def builtin_response(model: DemoModel, transactions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """What the live API would return for this request, computed by the built-in model."""
    results = score_builtin(model, transactions)
    bad = [{"index": r["index"], "error": r["error"]} for r in results if r["error"]]
    if bad:
        return {"statusCode": 400, "error": "invalid transaction(s)", "details": bad}
    return {
        "statusCode": 200,
        "model_version": f"built-in ({model.metadata.get('trained_at', '')[:10]})",
        "decision_threshold": round(model.threshold, 6),
        "predictions": [
            {k: r[k] for k in ("index", "transaction_id", "fraud_probability", "is_fraud")} for r in results
        ],
    }


def explain(model: DemoModel, transaction: Dict[str, Any], top: int = 10) -> pd.DataFrame:
    """Per-feature contributions to this transaction's score (SHAP values from XGBoost, in log-odds).

    Positive values push towards fraud, negative towards genuine. The bias plus all contributions
    add up to the model's log-odds, so the explanation is exact for this model, not an estimate.
    """
    vector = F.prepare(transaction)
    contribs = model.booster.predict(xgb.DMatrix(np.asarray([vector], dtype=float)), pred_contribs=True)[0]
    names = list(F.FEATURE_NAMES)
    medians = model.metadata.get("genuine_medians", {})
    rec = F.normalize_record(transaction)
    rows = []
    for j, name in enumerate(names):
        if name in HOUR_FEATURES:
            continue
        rows.append(
            {
                "feature": "Amount (€)" if name == "amount" else name,
                "value": round(vector[j], 4),
                "typical_genuine": medians.get(name),
                "contribution": float(contribs[j]),
            }
        )
    hour_idx = [names.index(h) for h in HOUR_FEATURES]
    rows.append(
        {
            "feature": "Hour of day",
            "value": hour_of_day(rec["Time"]),
            "typical_genuine": None,
            "contribution": float(sum(contribs[j] for j in hour_idx)),
        }
    )
    frame = pd.DataFrame(rows)
    frame["direction"] = np.where(frame["contribution"] >= 0, "towards fraud", "towards genuine")
    frame = frame.reindex(frame["contribution"].abs().sort_values(ascending=False).index)
    frame.attrs["bias"] = float(contribs[-1])
    frame.attrs["log_odds"] = float(contribs.sum())
    return frame.head(top).reset_index(drop=True)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------- batch


def score_frame(model: DemoModel, df: pd.DataFrame, engine: str = "builtin", stage: str = "prod") -> pd.DataFrame:
    """Score every row of an uploaded CSV. Returns the input with fraud_probability, decision and error."""
    transactions = frame_to_transactions(df)
    if engine == "live":
        results = live_score(stage, transactions)
    else:
        results = score_builtin(model, transactions)
    out = df.copy()
    out["fraud_probability"] = [r.get("fraud_probability") for r in results]
    out["decision"] = ["invalid" if r.get("error") else ("FRAUD" if r.get("is_fraud") else "genuine") for r in results]
    out["error"] = [r.get("error") for r in results]
    return out


def missing_columns(df: pd.DataFrame) -> List[str]:
    present = {str(c).strip().lower() for c in df.columns}
    return [c for c in F.RAW_FEATURE_COLUMNS if c.lower() not in present]


def label_column(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        if str(col).strip().lower() == F.LABEL_COLUMN.lower():
            return col
    return None


# ---------------------------------------------------------------------------- model performance


def threshold_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = p >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "flagged": tp + fp,
    }


# ---------------------------------------------------------------------------- drift


def market_shift(df: pd.DataFrame, seed: int = 321) -> pd.DataFrame:
    """The same market change as the AWS demo (Phase 10): larger amounts, more night activity, V1-V7 moved."""
    from scripts.generate_data import apply_drift

    return apply_drift(df, seed=seed)


def drift_report(model: DemoModel, df: pd.DataFrame) -> Dict[str, Any]:
    """Compare rows with the training baseline, exactly like the drift-monitor Lambda does."""
    vectors, _ = _encode(frame_to_transactions(df))
    rows = [v for v in vectors if v is not None]
    if not rows:
        raise ValueError("no valid transactions to check")
    report = F.compute_drift(model.baseline, rows)
    report["skipped_invalid"] = len(vectors) - len(rows)
    report["alarm"] = report["drifted_share"] >= ALARM_SHARE
    return report


def drift_table(report: Dict[str, Any]) -> pd.DataFrame:
    frame = pd.DataFrame(
        [
            {
                "feature": name,
                "psi": f["psi"],
                "drifted": bool(f["drifted"]),
                "baseline_mean": f.get("baseline_mean"),
                "current_mean": f.get("current_mean"),
            }
            for name, f in report["features"].items()
        ]
    )
    return frame.sort_values("psi", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------- live AWS


def live_status(stage: str) -> Dict[str, Any]:
    """Can this machine call the live API? Never raises: returns ok=False with a reason."""
    try:
        import boto3

        from src import config

        session = boto3.session.Session()
        if session.get_credentials() is None:
            return {"ok": False, "reason": "not signed in to AWS on this machine (run `aws login`)"}
        name = config.API_FUNCTION_NAMES[stage]
        client = boto3.client("lambda", region_name=config.region())
        client.get_function(FunctionName=name)
        return {"ok": True, "function": name, "region": config.region()}
    except Exception as exc:  # noqa: BLE001 - shown to the user as the reason
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"[:300]}


def live_response(stage: str, transactions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    from scripts.api_client import ApiClient

    return ApiClient(stage).score(list(transactions))


def live_score(stage: str, transactions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Score through the live API in batches of 100; invalid rows are checked locally first."""
    _, errors = _encode(transactions)
    results: List[Dict[str, Any]] = [
        {
            "index": i,
            "transaction_id": t.get("transaction_id"),
            "fraud_probability": None,
            "is_fraud": None,
            "error": errors[i],
        }
        for i, t in enumerate(transactions)
    ]
    valid = [i for i, e in enumerate(errors) if e is None]
    for start in range(0, len(valid), LIVE_BATCH):
        chunk = valid[start : start + LIVE_BATCH]
        resp = live_response(stage, [transactions[i] for i in chunk])
        if resp.get("statusCode") != 200:
            raise RuntimeError(f"live API returned {resp.get('statusCode')}: {resp.get('error')}")
        for pred in resp["predictions"]:
            i = chunk[pred["index"]]
            results[i]["fraud_probability"] = pred["fraud_probability"]
            results[i]["is_fraud"] = pred["is_fraud"]
    return results


def live_drift_report(stage: str = "prod") -> Dict[str, Any]:
    """The drift monitor's latest report from S3, plus the alarm's current state."""
    import boto3

    from src import config

    settings = config.get_settings()
    s3 = boto3.client("s3", region_name=settings.region)
    key = f"{config.MONITORING_PREFIX}/{stage}/reports/latest.json"
    body = s3.get_object(Bucket=settings.bucket, Key=key)["Body"].read()
    report = json.loads(body)
    alarm_name = f"{config.PROJECT}-drift-{stage}"
    alarms = boto3.client("cloudwatch", region_name=settings.region).describe_alarms(AlarmNames=[alarm_name])
    state = alarms["MetricAlarms"][0]["StateValue"] if alarms["MetricAlarms"] else "NOT FOUND"
    report["alarm_state"] = state
    report["alarm"] = report.get("drifted_share", 0) >= ALARM_SHARE
    report["source"] = f"s3://{settings.bucket}/{key}"
    return report
