"""Inference API (AWS Lambda): raw transactions in, fraud scores out.

Clients never build feature vectors themselves. This function:

1. validates and encodes each transaction with the SAME ``features.py`` used in
   training (no training/serving skew),
2. calls the SageMaker endpoint with CSV rows,
3. flags fraud at the decision threshold chosen for the deployed model version
   (read from the deployment record that ``scripts/deploy.py`` writes),
4. logs every scored transaction to S3 as JSON Lines. The drift monitor compares
   those logs with the training baseline (they replace endpoint data capture,
   which belongs to SageMaker Model Monitor; see the docs).

Invoke directly (boto3 ``lambda.invoke``) or through a Function URL / API Gateway:

    {"transactions": [{"transaction_id": "T-1", "Time": 40560, "V1": -1.36, ..., "V28": -0.02, "Amount": 149.62}]}

Environment variables:
    ENDPOINT_NAME        SageMaker endpoint to call (required)
    STAGE                staging | prod (log path and deployment record)
    LOG_BUCKET           artifact bucket: inference logs + deployment records
    LOG_PREFIX           default "inference-logs"
    DECISION_THRESHOLD   fallback threshold when no deployment record exists (0.5)
    MAX_BATCH            default 100
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import boto3

import features as F

_runtime = None
_s3 = None
_record_cache: Dict[str, Any] = {"loaded_at": 0.0, "record": None}
RECORD_TTL_SECONDS = 60


def _clients():
    global _runtime, _s3
    if _runtime is None:
        _runtime = boto3.client("sagemaker-runtime")
        _s3 = boto3.client("s3")
    return _runtime, _s3


def deployment_record(s3, stage: str) -> Dict[str, Any]:
    """The live model's deployment record (version, threshold), cached for a minute."""
    bucket = os.environ.get("LOG_BUCKET")
    if not bucket:
        return {}
    if time.time() - _record_cache["loaded_at"] > RECORD_TTL_SECONDS:
        try:
            obj = s3.get_object(Bucket=bucket, Key=f"deployments/{stage}/current.json")
            _record_cache["record"] = json.loads(obj["Body"].read())
        except Exception as exc:  # no deployment yet, or no permission: fall back to env
            print(f"WARNING: no deployment record for {stage}: {exc}")
            _record_cache["record"] = {}
        _record_cache["loaded_at"] = time.time()
    return _record_cache["record"] or {}


def _parse_event(event: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], bool]:
    """Return (transactions, is_http). Accepts direct-invoke and HTTP-style events."""
    is_http = isinstance(event, dict) and "body" in event and ("requestContext" in event or "headers" in event)
    payload: Any = event
    if is_http:
        body = event.get("body") or "{}"
        if event.get("isBase64Encoded"):
            import base64

            body = base64.b64decode(body).decode("utf-8")
        payload = json.loads(body)
    if isinstance(payload, dict) and "transactions" in payload:
        items = payload["transactions"]
    elif isinstance(payload, dict) and "transaction" in payload:
        items = [payload["transaction"]]
    elif isinstance(payload, list):
        items = payload
    else:
        items = [payload]
    if not isinstance(items, list) or not all(isinstance(t, dict) for t in items):
        raise ValueError("expected {'transactions': [ {...}, ... ]}")
    return items, is_http


def _response(status: int, payload: Dict[str, Any], is_http: bool) -> Dict[str, Any]:
    payload = dict(payload, statusCode=status)
    if is_http:
        return {"statusCode": status, "headers": {"Content-Type": "application/json"}, "body": json.dumps(payload)}
    return payload


def parse_predictions(body: str) -> List[float]:
    """Built-in XGBoost answers CSV (comma or newline separated) or JSON."""
    text = body.strip()
    if text.startswith("{") or text.startswith("["):
        data = json.loads(text)
        if isinstance(data, dict) and "predictions" in data:
            return [float(p["score"] if isinstance(p, dict) else p) for p in data["predictions"]]
        return [float(x) for x in data]
    return [float(x) for x in text.replace("\n", ",").split(",") if x.strip()]


def handler(event, context):  # noqa: ARG001 - Lambda signature
    started = time.time()
    endpoint = os.environ["ENDPOINT_NAME"]
    stage = os.environ.get("STAGE", "dev")
    max_batch = int(os.environ.get("MAX_BATCH", "100"))

    try:
        transactions, is_http = _parse_event(event)
    except (ValueError, json.JSONDecodeError) as exc:
        return _response(400, {"error": f"bad request: {exc}"}, is_http=False)
    if not transactions or len(transactions) > max_batch:
        return _response(400, {"error": f"send between 1 and {max_batch} transactions"}, is_http)

    vectors, errors = [], []
    for i, raw in enumerate(transactions):
        try:
            vectors.append(F.prepare(raw))
        except ValueError as exc:
            errors.append({"index": i, "error": str(exc)})
    if errors:
        return _response(400, {"error": "invalid transaction(s)", "details": errors}, is_http)

    runtime, s3 = _clients()
    record = deployment_record(s3, stage)
    threshold = float(record.get("decision_threshold") or os.environ.get("DECISION_THRESHOLD", "0.5"))

    result = runtime.invoke_endpoint(
        EndpointName=endpoint,
        ContentType="text/csv",
        Accept="text/csv",
        Body="\n".join(F.to_csv_line(v) for v in vectors).encode("utf-8"),
    )
    scores = parse_predictions(result["Body"].read().decode("utf-8"))
    if len(scores) != len(vectors):
        message = f"endpoint returned {len(scores)} scores for {len(vectors)} rows"
        return _response(502, {"error": message}, is_http)

    now = datetime.now(timezone.utc)
    request_id = str(uuid.uuid4())
    predictions = [
        {
            "index": i,
            "transaction_id": transactions[i].get(F.ID_COLUMN),
            "fraud_probability": round(p, 6),
            "is_fraud": p >= threshold,
        }
        for i, p in enumerate(scores)
    ]
    _log_to_s3(s3, request_id, now, stage, endpoint, record.get("model_package_version"), vectors, scores)

    return _response(
        200,
        {
            "request_id": request_id,
            "endpoint": endpoint,
            "model_version": record.get("model_package_version"),
            "decision_threshold": threshold,
            "predictions": predictions,
            "latency_ms": int((time.time() - started) * 1000),
        },
        is_http,
    )


def _log_to_s3(s3, request_id, now, stage, endpoint, model_version, vectors, scores) -> None:
    bucket = os.environ.get("LOG_BUCKET")
    if not bucket:
        return
    prefix = os.environ.get("LOG_PREFIX", "inference-logs")
    lines = [
        json.dumps(
            {
                "request_id": request_id,
                "row": i,
                "timestamp": now.isoformat(),
                "stage": stage,
                "endpoint": endpoint,
                "model_version": model_version,
                "features": vector,
                "probability": round(p, 6),
            }
        )
        for i, (vector, p) in enumerate(zip(vectors, scores))
    ]
    key = f"{prefix}/{stage}/dt={now:%Y-%m-%d}/hour={now:%H}/{now:%H%M%S}-{request_id}.jsonl"
    try:
        s3.put_object(Bucket=bucket, Key=key, Body=("\n".join(lines) + "\n").encode("utf-8"))
    except Exception as exc:  # logging must never break predictions
        print(f"WARNING: failed to write inference log s3://{bucket}/{key}: {exc}")
