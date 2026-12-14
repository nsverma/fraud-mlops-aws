"""Tiny client for the fraud-scoring API Lambda (used by tests and the traffic simulator)."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import boto3
import pandas as pd

from scripts.generate_data import apply_drift, generate
from src import config

RAW_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


class ApiClient:
    def __init__(self, stage: str):
        self.function_name = config.API_FUNCTION_NAMES[stage]
        self._lambda = boto3.client("lambda", region_name=config.region())

    def score(self, transactions: List[Dict[str, Any]]) -> Dict[str, Any]:
        resp = self._lambda.invoke(
            FunctionName=self.function_name,
            InvocationType="RequestResponse",
            Payload=json.dumps({"transactions": transactions}).encode("utf-8"),
        )
        payload = json.loads(resp["Payload"].read())
        if resp.get("FunctionError"):
            raise RuntimeError(f"Lambda error: {payload}")
        return payload


def frame_to_transactions(df: pd.DataFrame, id_prefix: str = "T") -> List[Dict[str, Any]]:
    """Turn dataset rows into API requests: no label, NaN -> None, a transaction id added."""
    rows = df[RAW_COLUMNS].astype(object).where(df[RAW_COLUMNS].notna(), None)
    records = rows.to_dict(orient="records")
    for i, record in enumerate(records):
        record["transaction_id"] = f"{id_prefix}-{i:06d}"
    return records


def sample_transactions(n: int, seed: int, drift: bool = False, file: Optional[str] = None) -> pd.DataFrame:
    """n transactions from a CSV (e.g. the real creditcard.csv) or from the synthetic generator."""
    if file:
        df = pd.read_csv(file).dropna(subset=RAW_COLUMNS)
        df = df.sample(n=min(n, len(df)), random_state=seed)
    else:
        df = generate(max(n * 2, 1000), seed=seed, fraud_rate=0.0025, messy=False).sample(n=n, random_state=seed)
    return apply_drift(df, seed=seed) if drift else df
