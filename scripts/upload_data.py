"""Upload a new, immutable version of the raw training data to S3 (data versioning).

    python -m scripts.upload_data --file data/creditcard.csv          # the real Kaggle dataset
    python -m scripts.upload_data --file data/creditcard.csv --drift  # same data after a market shift
    python -m scripts.upload_data --generate                          # synthetic stand-in, no download

Layout in the artifact bucket:

    data/raw/versions/<version>/transactions.csv   immutable snapshot (never overwritten)
    data/raw/versions/<version>/_manifest.json     sha256, rows, frauds, source
    data/raw/latest/transactions.csv               copy of the newest version
    data/raw/latest/_manifest.json                 (the pipeline reads data/raw/latest/)

The manifest travels into the pipeline (preprocess.py copies it into
data_manifest.json, which every registered model version links to), so you can
always answer "which exact data trained model version N?".
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from datetime import datetime, timezone

import boto3
import pandas as pd

from scripts.generate_data import apply_drift, generate
from src import config

DATA_FILE = "transactions.csv"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", help="CSV in the Kaggle creditcard.csv schema")
    source.add_argument("--generate", action="store_true", help="generate synthetic transactions")
    parser.add_argument("--rows", type=int, default=200_000, help="synthetic rows")
    parser.add_argument("--fraud-rate", type=float, default=0.0025, help="synthetic fraud rate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drift", action="store_true", help="apply the market-shift transform")
    parser.add_argument("--version", help="version id (default: UTC timestamp)")
    parser.add_argument("--no-latest", action="store_true", help="do not update data/raw/latest/")
    args = parser.parse_args(argv)

    settings = config.get_settings()
    s3 = boto3.client("s3", region_name=settings.region)

    if args.file:
        df = pd.read_csv(args.file)
        src = {"type": "file", "path": args.file}
    else:
        df = generate(args.rows, args.seed, args.fraud_rate)
        src = {"type": "synthetic", "rows": args.rows, "fraud_rate": args.fraud_rate, "seed": args.seed}
    if args.drift:
        df = apply_drift(df, seed=args.seed + 1000)
    src["drift"] = args.drift

    body = df.to_csv(index=False).encode("utf-8")
    labels = pd.to_numeric(df.get("Class"), errors="coerce") if "Class" in df else None
    version = args.version or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest = {
        "version": version,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "sha256": hashlib.sha256(body).hexdigest(),
        "rows": int(len(df)),
        "frauds": int(labels.sum()) if labels is not None else None,
        "fraud_rate": float(labels.mean()) if labels is not None else None,
        "columns": len(df.columns),
        "source": src,
    }
    manifest_body = json.dumps(manifest, indent=2).encode("utf-8")

    version_prefix = f"{config.RAW_DATA_PREFIX}/versions/{version}"
    s3.upload_fileobj(io.BytesIO(body), settings.bucket, f"{version_prefix}/{DATA_FILE}")
    s3.put_object(Bucket=settings.bucket, Key=f"{version_prefix}/_manifest.json", Body=manifest_body)
    print(f"Uploaded version {version}: s3://{settings.bucket}/{version_prefix}/ ({len(df)} rows)")

    if not args.no_latest:
        latest_prefix = f"{config.RAW_DATA_PREFIX}/latest"
        old = s3.list_objects_v2(Bucket=settings.bucket, Prefix=f"{latest_prefix}/").get("Contents", [])
        if old:
            s3.delete_objects(Bucket=settings.bucket, Delete={"Objects": [{"Key": o["Key"]} for o in old]})
        s3.upload_fileobj(io.BytesIO(body), settings.bucket, f"{latest_prefix}/{DATA_FILE}")
        s3.put_object(Bucket=settings.bucket, Key=f"{latest_prefix}/_manifest.json", Body=manifest_body)
        print(f"Updated s3://{settings.bucket}/{latest_prefix}/ -> version {version}")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
