"""Drift monitor (AWS Lambda, runs hourly): the "monitoring & logging" box.

Every run it:

1. loads the training baseline profile for the stage
   (``s3://<bucket>/monitoring/<stage>/baseline_profile.json``, copied there by
   ``scripts/deploy.py`` when a model is promoted),
2. reads the last ``WINDOW_HOURS`` of inference logs written by the inference API,
3. computes the Population Stability Index (PSI) of every feature,
4. publishes CloudWatch metrics (namespace ``FraudMLOps/Drift``):
   ``DriftedFeatureShare``, ``MaxPSI``, ``SampleCount``, ``PredictionMean`` and
   ``PSI`` per feature,
5. writes a JSON drift report to ``s3://<bucket>/monitoring/<stage>/reports/``.

A CloudWatch alarm on ``DriftedFeatureShare`` (defined in infra/serving.yaml) is
the "model decay trigger": EventBridge sees the alarm and starts the training
pipeline again.

Pure standard library + boto3, so no Lambda layer is needed.

Environment variables (all optional except LOG_BUCKET and ENDPOINT_NAME):
    LOG_BUCKET, ENDPOINT_NAME, STAGE=prod, LOG_PREFIX=inference-logs,
    MONITORING_PREFIX=monitoring, WINDOW_HOURS=24, MIN_RECORDS=200,
    MAX_RECORDS=20000, PSI_THRESHOLD=0.2, METRIC_NAMESPACE=FraudMLOps/Drift
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import boto3

import features as F

_s3 = None
_cw = None


def _clients():
    global _s3, _cw
    if _s3 is None:
        _s3 = boto3.client("s3")
        _cw = boto3.client("cloudwatch")
    return _s3, _cw


def _setting(event: Dict[str, Any], name: str, default: str) -> str:
    return str(event.get(name.lower(), os.environ.get(name, default)))


def load_baseline(s3, bucket: str, key: str) -> Optional[Dict[str, Any]]:
    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
    except s3.exceptions.NoSuchKey:
        return None
    return json.loads(obj["Body"].read())


def hourly_prefixes(log_prefix: str, stage: str, now: datetime, window_hours: int) -> List[str]:
    start = now - timedelta(hours=window_hours - 1)
    hours = [start + timedelta(hours=h) for h in range(window_hours)]
    return [f"{log_prefix}/{stage}/dt={t:%Y-%m-%d}/hour={t:%H}/" for t in hours]


def read_logs(s3, bucket: str, prefixes: List[str], max_records: int):
    vectors: List[List[float]] = []
    probabilities: List[float] = []
    files = 0
    paginator = s3.get_paginator("list_objects_v2")
    for prefix in prefixes:
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for item in page.get("Contents", []):
                files += 1
                body = s3.get_object(Bucket=bucket, Key=item["Key"])["Body"].read().decode("utf-8")
                for line in body.splitlines():
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    vectors.append(record["features"])
                    probabilities.append(float(record.get("probability", 0.0)))
                    if len(vectors) >= max_records:
                        return vectors, probabilities, files
    return vectors, probabilities, files


def publish_metrics(cw, namespace: str, endpoint: str, summary: Dict[str, Any]) -> None:
    dims = [{"Name": "Endpoint", "Value": endpoint}]
    data = [{"MetricName": "SampleCount", "Dimensions": dims, "Value": summary["n_rows"], "Unit": "Count"}]
    if "drifted_share" in summary:
        data += [
            {"MetricName": "DriftedFeatureShare", "Dimensions": dims, "Value": summary["drifted_share"]},
            {"MetricName": "MaxPSI", "Dimensions": dims, "Value": summary["max_psi"]},
            {"MetricName": "PredictionMean", "Dimensions": dims, "Value": summary["prediction_mean"]},
        ]
        for name, info in summary["features"].items():
            data.append(
                {
                    "MetricName": "PSI",
                    "Dimensions": dims + [{"Name": "Feature", "Value": name}],
                    "Value": info["psi"],
                }
            )
    for i in range(0, len(data), 20):
        cw.put_metric_data(Namespace=namespace, MetricData=data[i : i + 20])


def handler(event, context):  # noqa: ARG001 - Lambda signature
    event = event if isinstance(event, dict) else {}
    s3, cw = _clients()
    bucket = os.environ["LOG_BUCKET"]
    endpoint = os.environ["ENDPOINT_NAME"]
    stage = _setting(event, "STAGE", "prod")
    log_prefix = _setting(event, "LOG_PREFIX", "inference-logs")
    monitoring_prefix = _setting(event, "MONITORING_PREFIX", "monitoring")
    window_hours = int(_setting(event, "WINDOW_HOURS", "24"))
    min_records = int(_setting(event, "MIN_RECORDS", "200"))
    max_records = int(_setting(event, "MAX_RECORDS", "20000"))
    psi_threshold = float(_setting(event, "PSI_THRESHOLD", "0.2"))
    namespace = _setting(event, "METRIC_NAMESPACE", "FraudMLOps/Drift")

    now = datetime.now(timezone.utc)
    baseline_key = f"{monitoring_prefix}/{stage}/baseline_profile.json"
    profile = load_baseline(s3, bucket, baseline_key)
    if profile is None:
        print(f"No baseline at s3://{bucket}/{baseline_key}; deploy a model to {stage} first.")
        return {"status": "no_baseline", "baseline": f"s3://{bucket}/{baseline_key}"}

    prefixes = hourly_prefixes(log_prefix, stage, now, window_hours)
    vectors, probabilities, files = read_logs(s3, bucket, prefixes, max_records)
    summary: Dict[str, Any] = {
        "status": "ok",
        "checked_at": now.isoformat(),
        "endpoint": endpoint,
        "stage": stage,
        "window_hours": window_hours,
        "log_files": files,
        "n_rows": len(vectors),
    }

    if len(vectors) < min_records:
        summary["status"] = "insufficient_data"
        summary["detail"] = f"{len(vectors)} records < MIN_RECORDS={min_records}"
        publish_metrics(cw, namespace, endpoint, summary)
        print(json.dumps(summary))
        return summary

    drift = F.compute_drift(profile, vectors, psi_threshold=psi_threshold)
    summary.update(drift)
    summary["prediction_mean"] = sum(probabilities) / len(probabilities)
    summary["baseline_positive_rate"] = profile.get("positive_rate")
    summary["drifted_feature_names"] = sorted(n for n, f in drift["features"].items() if f["drifted"])

    publish_metrics(cw, namespace, endpoint, summary)
    report = json.dumps(summary, indent=2)
    s3.put_object(Bucket=bucket, Key=f"{monitoring_prefix}/{stage}/reports/{now:%Y-%m-%dT%H-%M-%S}.json", Body=report)
    s3.put_object(Bucket=bucket, Key=f"{monitoring_prefix}/{stage}/reports/latest.json", Body=report)
    print(
        f"rows={summary['n_rows']} drifted={drift['drifted_features']}/{len(drift['features'])} "
        f"share={drift['drifted_share']:.2f} max_psi={drift['max_psi']:.3f} "
        f"features={summary['drifted_feature_names']}"
    )
    return {k: v for k, v in summary.items() if k != "features"}
