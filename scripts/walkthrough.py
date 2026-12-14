"""Run the project one step at a time on your own computer, with the real code, to see what each step does.

    python -m scripts.walkthrough 1      # step 1: data exploration
    python -m scripts.walkthrough 2      # step 2: data validation
    ...                                  # run them in order: each step uses what the one before made
    python -m scripts.walkthrough 11     # step 11: drift alarm and retraining
    python -m scripts.walkthrough all    # all eleven, one after another
    python -m scripts.walkthrough list   # what each step does

Every step runs the same files that run on AWS. Only the AWS services are swapped for local
stand-ins, so you need no AWS account and nothing costs money:

    S3                   ->  the folder build/walkthrough/s3/
    SageMaker jobs       ->  the same scripts (preprocess.py, evaluate.py), run on this computer
    SageMaker training   ->  XGBoost on this computer, with the pipeline's own settings
    SageMaker endpoint   ->  the trained model, loaded on this computer
    Lambda functions     ->  the same handler functions (inference_api.py, drift_monitor.py), called here
    CloudWatch           ->  the metrics, printed on screen

Uses data/creditcard.csv if it is there, otherwise synthetic transactions.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import sys
import tarfile
import time
import warnings
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
for _path in (os.path.join(ROOT, "src", "ml"), os.path.join(ROOT, "src", "lambdas")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import evaluate  # noqa: E402  (src/ml/evaluate.py: the pipeline's evaluation job)
import features as F  # noqa: E402  (src/ml/features.py: shared by training, the API and the monitor)
import preprocess  # noqa: E402  (src/ml/preprocess.py: the pipeline's validation and preparation job)
from scripts import explore_data, upload_data  # noqa: E402
from scripts.generate_data import apply_drift, generate  # noqa: E402
from src import config  # noqa: E402
from src.pipeline.hyperparameters import DEFAULT_HYPERPARAMETERS, PR_AUC_GATE  # noqa: E402

# The SageMaker XGBoost container names the model file "xgboost-model", with no extension; XGBoost
# warns about the missing extension every time it saves or loads it. The format is right, so hide that.
warnings.filterwarnings("ignore", message=r".*(UBJSON|Unknown file format).*")

WORK = os.path.join("build", "walkthrough")
BUCKET = "fraud-mlops-local"
STAGE = "prod"
ENDPOINT = "fraud-mlops-prod"
ALARM_SHARE = 0.2  # the drift alarm in infra/serving.yaml fires at this share of drifted features
LINE = "=" * 78
RULE = "-" * 78


# ---------------------------------------------------------------------------- local stand-ins for AWS


class LocalS3:
    """The few S3 calls this project makes, stored as files under build/walkthrough/s3/<bucket>/<key>."""

    class exceptions:  # noqa: N801  (mirrors boto3's client.exceptions)
        class NoSuchKey(Exception):
            pass

    def __init__(self, root: str):
        self.root = root

    def _path(self, bucket: str, key: str) -> str:
        return os.path.join(self.root, bucket, *key.split("/"))

    def put_object(self, Bucket: str, Key: str, Body, **_):  # noqa: N803
        path = self._path(Bucket, Key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(Body.encode("utf-8") if isinstance(Body, str) else Body)
        return {}

    def upload_fileobj(self, fileobj, bucket: str, key: str, **_):
        return self.put_object(Bucket=bucket, Key=key, Body=fileobj.read())

    def get_object(self, Bucket: str, Key: str, **_):  # noqa: N803
        path = self._path(Bucket, Key)
        if not os.path.exists(path):
            raise self.exceptions.NoSuchKey(Key)
        with open(path, "rb") as fh:
            return {"Body": io.BytesIO(fh.read())}

    def list_objects_v2(self, Bucket: str, Prefix: str = "", **_):  # noqa: N803
        base = os.path.join(self.root, Bucket)
        keys = []
        for folder, _dirs, files in os.walk(base):
            for name in files:
                key = os.path.relpath(os.path.join(folder, name), base).replace(os.sep, "/")
                if key.startswith(Prefix):
                    keys.append(key)
        return {"Contents": [{"Key": k} for k in sorted(keys)]} if keys else {}

    def delete_objects(self, Bucket: str, Delete: Dict[str, Any], **_):  # noqa: N803
        for obj in Delete["Objects"]:
            os.remove(self._path(Bucket, obj["Key"]))
        return {}

    def get_paginator(self, _name: str):
        s3 = self
        return SimpleNamespace(paginate=lambda **kw: iter([s3.list_objects_v2(**kw)]))


class LocalEndpoint:
    """Stands in for the SageMaker endpoint: CSV rows in, one fraud probability per row out."""

    def __init__(self, booster: xgb.Booster):
        self.booster = booster

    def invoke_endpoint(self, EndpointName: str, Body: bytes, **_):  # noqa: N803
        rows = [[float(x) for x in line.split(",")] for line in Body.decode("utf-8").splitlines() if line.strip()]
        scores = self.booster.predict(xgb.DMatrix(np.asarray(rows)))
        return {"Body": io.BytesIO("\n".join(f"{p:.6f}" for p in scores).encode("utf-8"))}


class LocalCloudWatch:
    """Stands in for CloudWatch: keeps the metrics the drift monitor publishes."""

    def __init__(self):
        self.metrics: List[Dict[str, Any]] = []

    def put_metric_data(self, Namespace: str, MetricData: List[Dict[str, Any]]):  # noqa: N803
        self.metrics.extend(MetricData)
        return {}


@contextlib.contextmanager
def patched(target, name: str, value):
    old = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, old)


@contextlib.contextmanager
def quiet(log_path: str):
    """Send a script's own (long) output to a log file; the walkthrough prints a summary instead."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as fh, contextlib.redirect_stdout(fh):
        yield


# ---------------------------------------------------------------------------- shared helpers


def p(path: str) -> str:
    return os.path.relpath(path)


def header(number: int, title: str, files: str, on_aws: str, why: str) -> None:
    print(LINE)
    print(f"STEP {number} of 11 - {title}")
    print(f"Real code : {files}")
    print(f"On AWS    : {on_aws}")
    print(f"Why       : {why}")
    print(RULE)


def footer(outputs: List[str], next_step: str) -> None:
    print(RULE)
    if outputs:
        print("Look at   : " + "\n            ".join(outputs))
    print(f"Next      : {next_step}")
    print(LINE)


def need(path: str, step: int) -> None:
    if not os.path.exists(path):
        raise SystemExit(f"{p(path)} is missing: run step {step} first (python -m scripts.walkthrough {step}).")


def load_raw(args) -> pd.DataFrame:
    if os.path.exists(args.file):
        return pd.read_csv(args.file)
    return generate(rows=args.rows, seed=42, fraud_rate=args.fraud_rate)


def data_label(args) -> str:
    return args.file if os.path.exists(args.file) else f"synthetic data ({args.file} not found)"


def source_args(args) -> List[str]:
    if os.path.exists(args.file):
        return ["--file", args.file]
    return ["--generate", "--rows", str(args.rows), "--fraud-rate", str(args.fraud_rate), "--seed", "42"]


def run_dir(version: int) -> str:
    return os.path.join(WORK, f"pipeline-v{version}")


def local_s3() -> LocalS3:
    return LocalS3(os.path.join(WORK, "s3"))


def read_split(path: str):
    frame = pd.read_csv(path, header=None)
    return frame.iloc[:, 1:].to_numpy(), frame[0].to_numpy()


def valid_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """Rows the API accepts: numbers only, inside features.py's sanity ranges, label 0 or 1."""
    clean = raw[F.RAW_FEATURE_COLUMNS + [F.LABEL_COLUMN]].apply(pd.to_numeric, errors="coerce").dropna()
    keep = clean[F.LABEL_COLUMN].isin([0, 1])
    for col, (low, high) in F.RANGES.items():
        keep &= clean[col].between(low, high)
    return clean[keep].drop_duplicates().reset_index(drop=True)


def test_period(raw: pd.DataFrame) -> pd.DataFrame:
    """The latest 15% of transactions by time: the part of the data no model trained on."""
    clean = valid_rows(raw).sort_values("Time", kind="stable")
    return clean.iloc[int(len(clean) * 0.85) :].reset_index(drop=True)


def transactions(rows: pd.DataFrame, prefix: str) -> List[Dict[str, Any]]:
    out = []
    for i, row in enumerate(rows[F.RAW_FEATURE_COLUMNS].to_dict("records")):
        out.append({"transaction_id": f"{prefix}-{i + 1:04d}", **{k: float(v) for k, v in row.items()}})
    return out


# ---------------------------------------------------------------------------- the pipeline pieces


def prepare(version: int, raw_csv: str) -> Dict[str, Any]:
    """Steps 2 and 3 as the pipeline runs them: the real preprocess.py on a SageMaker-style folder."""
    base = run_dir(version)
    if os.path.exists(base):
        shutil.rmtree(base)
    os.makedirs(os.path.join(base, "input"))
    shutil.copy(raw_csv, os.path.join(base, "input", "transactions.csv"))
    manifest = os.path.join(os.path.dirname(raw_csv), "_manifest.json")
    if os.path.exists(manifest):
        shutil.copy(manifest, os.path.join(base, "input", "_manifest.json"))
    log = os.path.join(WORK, "logs", f"preprocess-v{version}.log")
    try:
        with quiet(log):
            preprocess.main(["--base-dir", base])
    except preprocess.DataValidationError:
        pass  # the report below says which check failed
    with open(os.path.join(base, "reports", "validation_report.json")) as fh:
        report = json.load(fh)
    report["log"] = log
    return report


def train(version: int) -> Dict[str, Any]:
    """Step 5: XGBoost with the pipeline's hyperparameters; saved the way SageMaker saves it."""
    base = run_dir(version)
    need(os.path.join(base, "train", "train.csv"), 3)
    hp = dict(DEFAULT_HYPERPARAMETERS)
    num_round, early_stopping = hp.pop("num_round"), hp.pop("early_stopping_rounds")
    X_tr, y_tr = read_split(os.path.join(base, "train", "train.csv"))
    X_va, y_va = read_split(os.path.join(base, "validation", "validation.csv"))
    started = time.time()
    booster = xgb.train(
        hp,
        xgb.DMatrix(X_tr, label=y_tr),
        num_boost_round=num_round,
        evals=[(xgb.DMatrix(X_va, label=y_va), "validation")],
        early_stopping_rounds=early_stopping,
        verbose_eval=50,
    )
    model_dir = os.path.join(base, "model")
    os.makedirs(model_dir, exist_ok=True)
    model_file = os.path.join(model_dir, "xgboost-model")
    booster.save_model(model_file)
    with tarfile.open(os.path.join(model_dir, "model.tar.gz"), "w:gz") as tar:
        tar.add(model_file, arcname="xgboost-model")
    return {
        "rows": int(len(y_tr)),
        "frauds": int(y_tr.sum()),
        "best_round": int(booster.best_iteration) + 1,
        "validation_pr_auc": float(booster.best_score),
        "seconds": time.time() - started,
        "model": os.path.join(model_dir, "model.tar.gz"),
    }


def evaluate_and_register(version: int) -> Dict[str, Any]:
    """Step 6: the real evaluate.py, then the quality gate and a registry entry (a local JSON file)."""
    base = run_dir(version)
    need(os.path.join(base, "model", "model.tar.gz"), 5)
    with quiet(os.path.join(WORK, "logs", f"evaluate-v{version}.log")):
        evaluate.main(["--base-dir", base])
    with open(os.path.join(base, "evaluation", "evaluation.json")) as fh:
        report = json.load(fh)
    pr_auc = report["binary_classification_metrics"]["pr_auc"]["value"]
    report["passed_gate"] = pr_auc >= PR_AUC_GATE
    if report["passed_gate"]:
        registry = os.path.join(WORK, "registry")
        os.makedirs(registry, exist_ok=True)
        entry = {
            "model_version": version,
            "status": "PendingManualApproval",
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "model": os.path.join(base, "model", "model.tar.gz"),
            "evaluation": os.path.join(base, "evaluation", "evaluation.json"),
            "baseline_profile": os.path.join(base, "baseline", "baseline_profile.json"),
            "decision_threshold": report["decision_threshold"],
        }
        with open(os.path.join(registry, f"model-v{version}.json"), "w") as fh:
            json.dump(entry, fh, indent=2)
    return report


def print_metrics(report: Dict[str, Any]) -> None:
    m = report["binary_classification_metrics"]
    cm = m["confusion_matrix"]
    caught, missed = int(cm["1"]["1"]), int(cm["1"]["0"])
    blocked, passed = int(cm["0"]["1"]), int(cm["0"]["0"])
    print(f"Test period: {report['test_rows']:,} transactions, {report['test_frauds']} of them fraud")
    chance = report["test_frauds"] / report["test_rows"]
    print(f"  PR-AUC     {m['pr_auc']['value']:.3f}   (the main score: 1.0 is perfect, guessing scores {chance:.3f})")
    print(f"  Precision  {m['precision']['value']:.3f}   (of the transactions it blocks, the share that are fraud)")
    print(f"  Recall     {m['recall']['value']:.3f}   (of the frauds, the share it catches)")
    print(f"  Threshold  {report['decision_threshold']:.3f}   (chosen on the validation period, not the test)")
    print("  Confusion matrix:")
    print(f"    frauds caught {caught:>7,}    frauds missed     {missed:>7,}")
    print(f"    genuine passed {passed:>6,}    genuine blocked   {blocked:>7,}")


_BOOSTERS: Dict[str, xgb.Booster] = {}


def call_api(event: Dict[str, Any]) -> Dict[str, Any]:
    """Call the real scoring Lambda (src/lambdas/inference_api.py) with local S3 and a local endpoint."""
    import inference_api

    record = json.loads(local_s3().get_object(Bucket=BUCKET, Key=f"deployments/{STAGE}/current.json")["Body"].read())
    model_dir = os.path.dirname(record["model"])
    if model_dir not in _BOOSTERS:
        _BOOSTERS[model_dir] = evaluate.load_model(model_dir)
    booster = _BOOSTERS[model_dir]
    os.environ.update(ENDPOINT_NAME=ENDPOINT, STAGE=STAGE, LOG_BUCKET=BUCKET)
    inference_api._runtime, inference_api._s3 = LocalEndpoint(booster), local_s3()
    inference_api._record_cache.update(loaded_at=0.0, record=None)
    with contextlib.redirect_stdout(io.StringIO()):
        return inference_api.handler(event, None)


def send_traffic(rows: pd.DataFrame, prefix: str) -> int:
    sent = 0
    for start in range(0, len(rows), 100):
        response = call_api({"transactions": transactions(rows.iloc[start : start + 100], prefix)})
        if response["statusCode"] != 200:
            raise SystemExit(f"The API answered {response['statusCode']}: {response.get('error')}")
        sent += len(response["predictions"])
    return sent


def run_monitor() -> Dict[str, Any]:
    """Call the real drift-monitor Lambda (src/lambdas/drift_monitor.py) with local S3 and CloudWatch."""
    import drift_monitor

    os.environ.update(LOG_BUCKET=BUCKET, ENDPOINT_NAME=ENDPOINT)
    cw = LocalCloudWatch()
    drift_monitor._s3, drift_monitor._cw = local_s3(), cw
    with contextlib.redirect_stdout(io.StringIO()):
        summary = drift_monitor.handler({"stage": STAGE}, None)
    if summary.get("status") != "ok":
        return summary
    report = json.loads(
        local_s3()
        .get_object(Bucket=BUCKET, Key=f"{config.MONITORING_PREFIX}/{STAGE}/reports/latest.json")["Body"]
        .read()
    )
    report["cloudwatch_metrics"] = len(cw.metrics)
    report["status"] = summary.get("status")
    return report


def print_drift(report: Dict[str, Any]) -> bool:
    features = sorted(report["features"].items(), key=lambda kv: kv[1]["psi"], reverse=True)
    print(f"Checked {report['n_rows']:,} logged transactions against the training baseline.")
    print("  Feature      PSI    (above 0.2 = drifted)")
    for name, info in features[:8]:
        print(f"  {name:<11} {info['psi']:6.3f}  {'DRIFTED' if info['drifted'] else ''}")
    share = report["drifted_share"]
    alarm = share >= ALARM_SHARE
    print(f"  ... {len(features) - 8} more features")
    print(f"Drifted features: {report['drifted_features']} of {len(features)} (share {share:.2f})")
    print(f"CloudWatch metrics published: {report['cloudwatch_metrics']}")
    print(
        f"Drift alarm: {'ALARM' if alarm else 'OK'}  "
        f"(it fires when the share is {ALARM_SHARE} or more, that is {int(ALARM_SHARE * 31 + 0.999)} of 31 features)"
    )
    return alarm


def tree(folder: str, limit: int = 12) -> None:
    shown = 0
    for current, _dirs, files in sorted(os.walk(folder)):
        for name in sorted(files):
            if shown < limit:
                size = os.path.getsize(os.path.join(current, name))
                print(f"  {p(os.path.join(current, name))}  ({size:,} bytes)")
            shown += 1
    if shown > limit:
        print(f"  ... and {shown - limit} more files")


# ---------------------------------------------------------------------------- the eleven steps


def step1(args) -> None:
    header(
        1,
        "Data exploration",
        "scripts/explore_data.py",
        "nothing: you explore on your own computer before building anything (same as `make explore`)",
        "every later decision (the metric, the split, the features) rests on what the data looks like",
    )
    explore_data.main(source_args(args)[:2] if os.path.exists(args.file) else ["--generate", "--rows", str(args.rows)])
    print()
    print("Open the report: it ends with a table of each finding and the decision it led to.")
    footer(["reports/eda/summary.md"], "python -m scripts.walkthrough 2")


def step2(args) -> None:
    header(
        2,
        "Data validation",
        "src/ml/preprocess.py (dataset_checks), src/ml/features.py (columns and sanity ranges)",
        "the first job of the SageMaker Pipeline (`make pipeline`), on every new data version",
        "bad data must stop here, before any money is spent on training",
    )
    raw = load_raw(args)
    print(f"Data: {data_label(args)}, {len(raw):,} rows")
    checks = preprocess.dataset_checks(raw, min_rows=1000)
    for c in checks:
        print(f"  {'PASS' if c['passed'] else 'FAIL'}  {c['check']:<26} {c['detail']}")
    print("  (2 more checks, invalid_row_rate and frauds_per_split, run in step 3 after cleaning)")
    if not all(c["passed"] for c in checks):
        print("A check failed: on AWS the pipeline would stop here and send you an alert.")
    else:
        print("All checks passed: the pipeline would carry on to step 3.")
    footer([], "python -m scripts.walkthrough 3")


def step3(args) -> None:
    header(
        3,
        "Data preparation and features",
        "src/ml/preprocess.py (the whole script), src/ml/features.py (encode_record)",
        "the same SageMaker Processing job as step 2; its files go to S3 for the next jobs",
        "the model learns from the past and is tested on the future, with the features the API will build",
    )
    os.makedirs(WORK, exist_ok=True)
    raw = load_raw(args)
    raw_csv = args.file
    if not os.path.exists(args.file):
        raw_csv = os.path.join(WORK, "synthetic.csv")
        raw.to_csv(raw_csv, index=False)
    print(f"Running: python src/ml/preprocess.py --base-dir {p(run_dir(1))}   (data: {data_label(args)})")
    report = prepare(1, raw_csv)
    for c in report["checks"][-2:]:
        print(f"  {'PASS' if c['passed'] else 'FAIL'}  {c['check']:<26} {c['detail']}")
    if not report["passed"]:
        raise SystemExit(f"Validation failed; the full report is in {p(report['log'])}")
    with open(os.path.join(run_dir(1), "reports", "data_manifest.json")) as fh:
        manifest = json.load(fh)
    print(f"Rows in: {report['rows_in']:,}; after dropping duplicates and invalid rows: {report['rows_out']:,}")
    for part in ("train", "validation", "test"):
        print(f"  {part:<10} {manifest['rows'][part]:>8,} rows, {manifest['frauds'][part]:>4} frauds")
    print("Split by time: train = oldest 70%, validation = next 15%, test = newest 15%.")
    example = test_period(raw).iloc[0]
    raw_record = {c: example[c] for c in F.RAW_FEATURE_COLUMNS}
    vector = F.prepare(raw_record)
    print("One transaction, before and after features.py:")
    print(f"  raw:     Time={example['Time']:.0f} s, Amount={example['Amount']:.2f}, V1={example['V1']:.3f} ... V28")
    print(
        f"  encoded: V1..V28 unchanged, amount={vector[28]:.2f}, hour_sin={vector[29]:.3f}, hour_cos={vector[30]:.3f}"
        f"  ({len(vector)} numbers: {', '.join(F.FEATURE_NAMES[-3:])} replace Time and Amount)"
    )
    footer(
        [
            f"{p(run_dir(1))}/train/train.csv  (label first, then the 31 features, no header)",
            f"{p(run_dir(1))}/baseline/baseline_profile.json  (what normal data looks like, for step 10)",
            f"{p(run_dir(1))}/reports/validation_report.json  (all 8 checks)",
            f"{p(report['log'])}  (everything preprocess.py printed)",
        ],
        "python -m scripts.walkthrough 4",
    )


def step4(args) -> None:
    header(
        4,
        "Data versioning",
        "scripts/upload_data.py",
        "`make data` uploads to the S3 bucket; on AWS you run it BEFORE `make pipeline`, which reads it",
        "you can always answer: which exact data trained model version N?",
    )
    settings = SimpleNamespace(bucket=BUCKET, region="local")
    with (
        patched(upload_data.boto3, "client", lambda *a, **k: local_s3()),
        patched(config, "get_settings", lambda: settings),
        quiet(os.path.join(WORK, "logs", "upload-v1.log")),
    ):
        upload_data.main(source_args(args) + ["--version", "v1"])
    prefix = f"{config.RAW_DATA_PREFIX}/versions/v1"
    manifest = json.loads(local_s3().get_object(Bucket=BUCKET, Key=f"{prefix}/_manifest.json")["Body"].read())
    print("Stored data version v1 (it is never overwritten; a new upload becomes v2):")
    tree(os.path.join(WORK, "s3", BUCKET, *config.RAW_DATA_PREFIX.split("/")))
    print("Its manifest:")
    for key in ("version", "rows", "frauds", "sha256"):
        print(f"  {key:<8} {manifest[key]}")
    footer(
        [f"{p(os.path.join(WORK, 's3', BUCKET, *prefix.split('/')))}/_manifest.json"], "python -m scripts.walkthrough 5"
    )


def step5(args) -> None:
    header(
        5,
        "Model training",
        "src/pipeline/hyperparameters.py (the settings), src/pipeline/pipeline.py (the training step)",
        "a SageMaker training job with the built-in XGBoost container (`make pipeline`)",
        "repeatable training with fixed settings; early stopping stops when validation PR-AUC stops improving",
    )
    print("Settings: " + ", ".join(f"{k}={v}" for k, v in DEFAULT_HYPERPARAMETERS.items()))
    print("Training (the number after aucpr is PR-AUC on the validation period):")
    result = train(1)
    print(f"Trained on {result['rows']:,} transactions ({result['frauds']} frauds) in {result['seconds']:.0f} s.")
    print(f"Best round: {result['best_round']}; validation PR-AUC there: {result['validation_pr_auc']:.3f}")
    footer([f"{p(result['model'])}  (the same format SageMaker writes)"], "python -m scripts.walkthrough 6")


def step6(args) -> None:
    header(
        6,
        "Evaluation and quality gate",
        "src/ml/evaluate.py; the gate value PR_AUC_GATE in src/pipeline/hyperparameters.py",
        "a SageMaker Processing job, then a condition step that registers the model or fails the run",
        "accuracy is meaningless when 99.8% of transactions are genuine; a weak model never reaches the registry",
    )
    print(f"Running: python src/ml/evaluate.py --base-dir {p(run_dir(1))}")
    report = evaluate_and_register(1)
    print_metrics(report)
    pr_auc = report["binary_classification_metrics"]["pr_auc"]["value"]
    if report["passed_gate"]:
        print(f"Quality gate: PR-AUC {pr_auc:.3f} >= {PR_AUC_GATE} -> PASS. Registered as model version 1,")
        print("status PendingManualApproval (on AWS: the SageMaker Model Registry).")
    else:
        print(f"Quality gate: PR-AUC {pr_auc:.3f} < {PR_AUC_GATE} -> FAIL. On AWS the pipeline run fails here.")
    footer(
        [f"{p(run_dir(1))}/evaluation/evaluation.json", f"{p(os.path.join(WORK, 'registry', 'model-v1.json'))}"],
        "python -m scripts.walkthrough 7",
    )


def step7(args) -> None:
    header(
        7,
        "Approval",
        "scripts/approve_model.py",
        "`make approve` changes the version's status in the SageMaker Model Registry",
        "a person, not a script, decides what goes to production",
    )
    path = os.path.join(WORK, "registry", "model-v1.json")
    need(path, 6)
    with open(path) as fh:
        entry = json.load(fh)
    with open(entry["evaluation"]) as fh:
        print_metrics(json.load(fh))
    print(f"Model version 1 status: {entry['status']}")
    answer = "y" if args.yes else input("Approve model version 1 for deployment? [y/N] ").strip().lower()
    if answer not in ("y", "yes"):
        print("Not approved: nothing will be deployed. Run this step again to approve.")
        footer([], "python -m scripts.walkthrough 7")
        return
    entry.update(status="Approved", approved_at=datetime.now(timezone.utc).isoformat())
    with open(path, "w") as fh:
        json.dump(entry, fh, indent=2)
    print("Approved. On AWS this sends an event that can start the GitHub deploy workflow.")
    footer([p(path)], "python -m scripts.walkthrough 8")


def step8(args) -> None:
    header(
        8,
        "Deployment",
        "scripts/deploy.py (the deployment record and baseline), infra/serving.yaml",
        "`make deploy-staging`, `make test-staging`, then `make deploy-prod`: real endpoints, blue/green",
        "the API needs to know which model is live and its threshold; the monitor needs its baseline",
    )
    path = os.path.join(WORK, "registry", "model-v1.json")
    need(path, 6)
    with open(path) as fh:
        entry = json.load(fh)
    if entry["status"] != "Approved":
        raise SystemExit("Model version 1 is not approved: run step 7 first.")
    s3 = local_s3()
    with open(entry["baseline_profile"], "rb") as fh:
        s3.put_object(Bucket=BUCKET, Key=f"{config.MONITORING_PREFIX}/{STAGE}/baseline_profile.json", Body=fh.read())
    record = {
        "decision_threshold": entry["decision_threshold"],
        "deployed_at": datetime.now(timezone.utc).isoformat(),
        "stage": STAGE,
        "endpoint": ENDPOINT,
        "model_package_version": entry["model_version"],
        "baseline_profile": f"s3://{BUCKET}/{config.MONITORING_PREFIX}/{STAGE}/baseline_profile.json",
        "model": entry["model"],
    }
    s3.put_object(Bucket=BUCKET, Key=f"deployments/{STAGE}/current.json", Body=json.dumps(record, indent=2))
    print("Deployed model version 1 to the (local) production endpoint. The deployment record the API reads:")
    print("  " + json.dumps(record, indent=2).replace("\n", "\n  "))
    footer(
        [
            f"{p(os.path.join(WORK, 's3', BUCKET, 'deployments', STAGE, 'current.json'))}",
            f"{p(os.path.join(WORK, 's3', BUCKET, config.MONITORING_PREFIX, STAGE, 'baseline_profile.json'))}",
        ],
        "python -m scripts.walkthrough 9",
    )


def step9(args) -> None:
    header(
        9,
        "Serving",
        "src/lambdas/inference_api.py (handler), src/ml/features.py (prepare)",
        "a Lambda function in front of the SageMaker endpoint; `make test-prod` and `make traffic` call it",
        "clients send raw transactions; the API checks, encodes, scores, decides and logs each one",
    )
    need(os.path.join(WORK, "s3", BUCKET, "deployments", STAGE, "current.json"), 8)
    period = test_period(load_raw(args))
    sample = pd.concat([period[period["Class"] == 1].head(2), period[period["Class"] == 0].head(3)])
    request = {"transactions": transactions(sample, "DEMO")}
    first = request["transactions"][0]
    print("Request (1 of 5 shown, shortened):")
    print(
        f'  {{"transaction_id": "{first["transaction_id"]}", "Time": {first["Time"]:.0f}, '
        f'"V1": {first["V1"]:.3f}, ..., "V28": {first["V28"]:.3f}, "Amount": {first["Amount"]:.2f}}}'
    )
    response = call_api(request)
    print(
        f"Response: status {response['statusCode']}, model version {response['model_version']}, "
        f"threshold {response['decision_threshold']:.3f}"
    )
    for pred, label in zip(response["predictions"], sample["Class"].astype(int)):
        decision = "BLOCK" if pred["is_fraud"] else "approve"
        truth = "fraud" if label == 1 else "genuine"
        print(
            f"  {pred['transaction_id']}  probability {pred['fraud_probability']:.4f}"
            f"  -> {decision:<8} (really {truth})"
        )
    if any(pred["is_fraud"] != bool(label) for pred, label in zip(response["predictions"], sample["Class"])):
        print("  A wrong answer is normal: no model catches every fraud (see recall in step 6).")
    bad = dict(first, Amount=-5)
    error = call_api({"transactions": [bad]})
    print(f"A bad transaction (Amount = -5) gets status {error['statusCode']}: {error['details'][0]['error']}")
    everyday = valid_rows(load_raw(args)).sample(n=500, random_state=1)
    sent = send_traffic(everyday, "NORMAL")
    print(f"Sent {sent} more transactions picked at random from the data, as `make traffic` does.")
    print("Every scored transaction is logged for the drift monitor:")
    tree(os.path.join(WORK, "s3", BUCKET, config.INFERENCE_LOG_PREFIX), limit=4)
    footer([], "python -m scripts.walkthrough 10")


def step10(args) -> None:
    header(
        10,
        "Monitoring",
        "src/lambdas/drift_monitor.py (handler), src/ml/features.py (compute_drift: PSI)",
        "a Lambda run every hour by EventBridge; `make drift-check` runs it now",
        "fraud patterns change; drift in the inputs shows up before accuracy drops",
    )
    need(os.path.join(WORK, "s3", BUCKET, config.INFERENCE_LOG_PREFIX), 9)
    report = run_monitor()
    if report["status"] != "ok":
        raise SystemExit(f"Monitor status: {report['status']} ({report.get('detail', '')})")
    alarm = print_drift(report)
    if not alarm:
        print("Normal traffic looks like the training data: no alarm, nothing to do.")
    footer(
        [f"{p(os.path.join(WORK, 's3', BUCKET, config.MONITORING_PREFIX, STAGE, 'reports', 'latest.json'))}"],
        "python -m scripts.walkthrough 11",
    )


def step11(args) -> None:
    header(
        11,
        "Drift alarm and retraining",
        "scripts/generate_data.py (apply_drift), the steps above again; the retrain rule is in infra/serving.yaml",
        "`make traffic-drift`, `make drift-check`; the alarm makes EventBridge start the pipeline",
        "the loop closes on its own: new data, new model, without anyone starting it",
    )
    need(os.path.join(WORK, "s3", BUCKET, config.INFERENCE_LOG_PREFIX), 9)
    pool = valid_rows(load_raw(args))
    shifted = apply_drift(pool.sample(n=3000, replace=len(pool) < 3000, random_state=2), seed=7)
    sent = send_traffic(shifted, "SHIFTED")
    print(f"A market change: sent {sent} shifted transactions (higher amounts, other hours, moved V-features).")
    report = run_monitor()
    alarm = print_drift(report)
    if not alarm:
        print("No alarm this time, so no retraining.")
        footer([], "done: the loop is complete")
        return
    print(RULE)
    print("The alarm starts the pipeline on the newest data version: steps 4, 2-3, 5 and 6 again.")
    settings = SimpleNamespace(bucket=BUCKET, region="local")
    with (
        patched(upload_data.boto3, "client", lambda *a, **k: local_s3()),
        patched(config, "get_settings", lambda: settings),
        quiet(os.path.join(WORK, "logs", "upload-v2.log")),
    ):
        upload_data.main(source_args(args) + ["--version", "v2", "--drift"])
    v2_csv = os.path.join(WORK, "s3", BUCKET, *config.RAW_DATA_PREFIX.split("/"), "versions", "v2", "transactions.csv")
    print("  step 4: stored data version v2 (the shifted market)")
    checks = prepare(2, v2_csv)
    print(f"  steps 2-3: {sum(c['passed'] for c in checks['checks'])} of {len(checks['checks'])} checks passed")
    if not checks["passed"]:
        raise SystemExit(f"Validation failed; see {p(checks['log'])}")
    result = train(2)
    print(f"  step 5: trained model version 2 ({result['best_round']} rounds, {result['seconds']:.0f} s)")
    evaluation = evaluate_and_register(2)
    print("  step 6: evaluated model version 2:")
    print_metrics(evaluation)
    if evaluation["passed_gate"]:
        print("Model version 2 passed the gate and waits for approval, as version 1 did in step 7.")
        print("On AWS: `make approve`, then `make deploy-staging`, `make test-staging`, `make deploy-prod`.")
    footer([p(os.path.join(WORK, "registry", "model-v2.json"))], "done: you have run the whole loop")


STEPS: Dict[int, Callable] = {
    1: step1,
    2: step2,
    3: step3,
    4: step4,
    5: step5,
    6: step6,
    7: step7,
    8: step8,
    9: step9,
    10: step10,
    11: step11,
}
TITLES = {
    1: "Data exploration (scripts/explore_data.py)",
    2: "Data validation (src/ml/preprocess.py)",
    3: "Data preparation and features (src/ml/preprocess.py, features.py)",
    4: "Data versioning (scripts/upload_data.py)",
    5: "Model training (src/pipeline/hyperparameters.py)",
    6: "Evaluation and quality gate (src/ml/evaluate.py)",
    7: "Approval (scripts/approve_model.py)",
    8: "Deployment (scripts/deploy.py)",
    9: "Serving (src/lambdas/inference_api.py)",
    10: "Monitoring (src/lambdas/drift_monitor.py)",
    11: "Drift alarm and retraining",
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the project one step at a time, locally, with the real code")
    parser.add_argument("step", help="1 to 11, 'all' or 'list'")
    parser.add_argument("--file", default="data/creditcard.csv", help="the dataset (synthetic data if missing)")
    parser.add_argument("--rows", type=int, default=284_807, help="synthetic rows when the file is missing")
    parser.add_argument("--fraud-rate", type=float, default=0.00172, help="synthetic fraud rate")
    parser.add_argument("--yes", action="store_true", help="approve in step 7 without asking")
    args = parser.parse_args(argv)

    if args.step == "list":
        for number, title in TITLES.items():
            print(f"  python -m scripts.walkthrough {number:<3} {title}")
        return 0
    numbers = list(STEPS) if args.step == "all" else [int(args.step)] if args.step.isdigit() else []
    if not numbers or any(n not in STEPS for n in numbers):
        parser.error("step must be 1 to 11, 'all' or 'list'")
    for number in numbers:
        STEPS[number](args)
        if len(numbers) > 1:
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
