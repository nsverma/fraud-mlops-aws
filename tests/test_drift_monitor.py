"""Tests for the drift-monitor Lambda against moto's fake S3 and CloudWatch."""

import json
from datetime import datetime, timezone

import boto3
import pytest
from moto import mock_aws

import drift_monitor
import features as F
from conftest import encode

BUCKET = "artifacts"
NAMESPACE = "FraudMLOps/Drift"


@pytest.fixture
def aws(monkeypatch, raw_df):
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        cw = boto3.client("cloudwatch", region_name="us-east-1")
        s3.create_bucket(Bucket=BUCKET)
        profile = F.build_profile(encode(shuffled(raw_df).iloc[:30_000]))
        profile["positive_rate"] = 0.005
        s3.put_object(Bucket=BUCKET, Key="monitoring/prod/baseline_profile.json", Body=json.dumps(profile))
        monkeypatch.setattr(drift_monitor, "_s3", s3)
        monkeypatch.setattr(drift_monitor, "_cw", cw)
        monkeypatch.setenv("LOG_BUCKET", BUCKET)
        monkeypatch.setenv("ENDPOINT_NAME", "fraud-mlops-prod")
        yield s3, cw


def shuffled(df):
    """Rows are time-ordered; a contiguous slice would cover only part of the day."""
    return df.dropna().sample(frac=1.0, random_state=0)


def write_logs(s3, rows, prefix="inference-logs/prod"):
    now = datetime.now(timezone.utc)
    key = f"{prefix}/dt={now:%Y-%m-%d}/hour={now:%H}/test.jsonl"
    s3.put_object(
        Bucket=BUCKET, Key=key, Body="\n".join(json.dumps({"features": r, "probability": 0.01}) for r in rows)
    )


def metric_names(cw):
    return {m["MetricName"] for m in cw.list_metrics(Namespace=NAMESPACE)["Metrics"]}


def test_no_drift_on_same_distribution(aws, raw_df):
    s3, cw = aws
    write_logs(s3, encode(shuffled(raw_df).iloc[30_000:31_000]))
    result = drift_monitor.handler({}, None)
    assert result["status"] == "ok" and result["n_rows"] == 1000
    assert result["drifted_share"] < 0.2
    assert {"DriftedFeatureShare", "MaxPSI", "SampleCount", "PSI", "PredictionMean"} <= metric_names(cw)
    report = json.loads(s3.get_object(Bucket=BUCKET, Key="monitoring/prod/reports/latest.json")["Body"].read())
    assert set(report["features"]) == set(F.FEATURE_NAMES)


def test_drift_detected_on_shifted_traffic(aws, drifted_df):
    s3, _ = aws
    write_logs(s3, encode(drifted_df.iloc[:2000]))
    result = drift_monitor.handler({}, None)
    assert result["drifted_share"] >= 0.2  # default alarm threshold in infra/serving.yaml
    assert {"amount", "V1", "V3"} <= set(result["drifted_feature_names"])


def test_documented_demo_mix_trips_the_alarm(aws):
    """`make traffic` (500 normal) then `make traffic-drift` (3,000 shifted) land in one 24h window."""
    from scripts.api_client import sample_transactions

    s3, _ = aws
    normal = encode(sample_transactions(500, seed=123))
    shifted = encode(sample_transactions(3000, seed=321, drift=True))
    write_logs(s3, normal + shifted)
    result = drift_monitor.handler({}, None)
    assert result["n_rows"] == 3500
    assert result["drifted_share"] >= 0.2


def test_insufficient_data(aws, raw_df):
    s3, cw = aws
    write_logs(s3, encode(raw_df.dropna().iloc[:50]))
    result = drift_monitor.handler({}, None)
    assert result["status"] == "insufficient_data"
    assert metric_names(cw) == {"SampleCount"}


def test_event_overrides(aws, raw_df):
    s3, _ = aws
    write_logs(s3, encode(raw_df.dropna().iloc[:50]))
    assert drift_monitor.handler({"min_records": 10}, None)["status"] == "ok"


def test_missing_baseline(aws):
    s3, _ = aws
    s3.delete_object(Bucket=BUCKET, Key="monitoring/prod/baseline_profile.json")
    assert drift_monitor.handler({}, None)["status"] == "no_baseline"


def test_hourly_prefixes_cross_midnight():
    now = datetime(2026, 12, 12, 1, 30, tzinfo=timezone.utc)
    prefixes = drift_monitor.hourly_prefixes("inference-logs", "prod", now, 3)
    assert prefixes == [
        "inference-logs/prod/dt=2026-12-11/hour=23/",
        "inference-logs/prod/dt=2026-12-12/hour=00/",
        "inference-logs/prod/dt=2026-12-12/hour=01/",
    ]
