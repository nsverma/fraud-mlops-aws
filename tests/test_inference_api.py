"""Tests for the fraud-scoring API Lambda with fake SageMaker runtime and S3 clients."""

import io
import json

import pytest

import features as F
import inference_api
from scripts.integration_test import FRAUD_LIKE, NORMAL


class FakeRuntime:
    """Scores 0.9 when V14 is strongly negative (the classic fraud signal), else 0.01."""

    def __init__(self, response_body=None):
        self.calls = []
        self.response_body = response_body

    def invoke_endpoint(self, **kwargs):
        self.calls.append(kwargs)
        rows = kwargs["Body"].decode().splitlines()
        body = self.response_body or "\n".join("0.9" if float(r.split(",")[13]) < -3 else "0.01" for r in rows)
        return {"Body": io.BytesIO(body.encode()), "InvokedProductionVariant": "AllTraffic"}


class FakeS3:
    class exceptions:  # noqa: N801 - mimics boto3
        class NoSuchKey(Exception):
            pass

    def __init__(self, record=None):
        self.objects = {}
        if record is not None:
            self.objects[("bucket", "deployments/prod/current.json")] = json.dumps(record).encode()

    def put_object(self, Bucket, Key, Body):
        self.objects[(Bucket, Key)] = Body

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise self.exceptions.NoSuchKey(Key)
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}


@pytest.fixture
def api(monkeypatch):
    runtime, s3 = FakeRuntime(), FakeS3({"decision_threshold": 0.42, "model_package_version": 3})
    monkeypatch.setattr(inference_api, "_runtime", runtime)
    monkeypatch.setattr(inference_api, "_s3", s3)
    monkeypatch.setattr(inference_api, "_record_cache", {"loaded_at": 0.0, "record": None})
    monkeypatch.setenv("ENDPOINT_NAME", "fraud-mlops-prod")
    monkeypatch.setenv("STAGE", "prod")
    monkeypatch.setenv("LOG_BUCKET", "bucket")
    return runtime, s3


def logs(s3):
    return {k: v for k, v in s3.objects.items() if k[1].startswith("inference-logs/")}


def test_batch_scoring_uses_the_deployed_threshold_and_logs(api):
    runtime, s3 = api
    resp = inference_api.handler({"transactions": [FRAUD_LIKE, NORMAL]}, None)
    assert resp["statusCode"] == 200
    assert resp["decision_threshold"] == 0.42 and resp["model_version"] == 3
    fraud, normal = resp["predictions"]
    assert (fraud["fraud_probability"], fraud["is_fraud"]) == (0.9, True)
    assert (normal["fraud_probability"], normal["is_fraud"]) == (0.01, False)
    assert fraud["transaction_id"] == "TEST-FRAUD"

    sent = runtime.calls[0]
    assert sent["ContentType"] == "text/csv"
    assert sent["Body"].decode().splitlines()[0] == F.to_csv_line(F.prepare(FRAUD_LIKE))

    (((bucket, key), body),) = logs(s3).items()
    assert bucket == "bucket" and key.startswith("inference-logs/prod/dt=")
    lines = [json.loads(line) for line in body.decode().splitlines()]
    assert len(lines) == 2 and lines[0]["features"] == F.prepare(FRAUD_LIKE) and lines[0]["model_version"] == 3


def test_threshold_falls_back_without_a_deployment_record(api, monkeypatch):
    monkeypatch.setattr(inference_api, "_s3", FakeS3())
    monkeypatch.setenv("DECISION_THRESHOLD", "0.95")
    resp = inference_api.handler({"transaction": FRAUD_LIKE}, None)
    assert resp["decision_threshold"] == 0.95
    assert resp["predictions"][0]["is_fraud"] is False  # 0.9 < 0.95


def test_invalid_transaction_returns_400_without_calling_endpoint(api):
    runtime, _ = api
    bad = {k: v for k, v in NORMAL.items() if k != "V14"}
    resp = inference_api.handler({"transactions": [NORMAL, bad]}, None)
    assert resp["statusCode"] == 400
    assert resp["details"][0]["index"] == 1 and "V14" in resp["details"][0]["error"]
    assert runtime.calls == []


def test_http_event_shape(api):
    event = {"headers": {}, "requestContext": {}, "body": json.dumps({"transaction": NORMAL})}
    resp = inference_api.handler(event, None)
    assert resp["statusCode"] == 200
    assert json.loads(resp["body"])["predictions"][0]["fraud_probability"] == 0.01


def test_batch_limit(api, monkeypatch):
    monkeypatch.setenv("MAX_BATCH", "3")
    assert inference_api.handler({"transactions": [NORMAL] * 4}, None)["statusCode"] == 400


def test_score_count_mismatch_is_502(api, monkeypatch):
    monkeypatch.setattr(inference_api, "_runtime", FakeRuntime(response_body="0.5"))
    assert inference_api.handler({"transactions": [NORMAL, NORMAL]}, None)["statusCode"] == 502


@pytest.mark.parametrize(
    "body,expected",
    [
        ("0.1,0.9", [0.1, 0.9]),
        ("0.1\n0.9\n", [0.1, 0.9]),
        ('{"predictions": [{"score": 0.1}, {"score": 0.9}]}', [0.1, 0.9]),
        ("[0.1, 0.9]", [0.1, 0.9]),
    ],
)
def test_parse_predictions_formats(body, expected):
    assert inference_api.parse_predictions(body) == expected
