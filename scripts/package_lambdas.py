"""Zip the Lambda code (+ the shared features module) and upload it to S3.

    python -m scripts.package_lambdas        # prints the S3 key for infra/serving.yaml

The key contains a content hash, so CloudFormation only updates the functions
when the code actually changed.
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
import zipfile

import boto3

from src import config

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
FILES = {
    "inference_api.py": os.path.join(ROOT, "src", "lambdas", "inference_api.py"),
    "drift_monitor.py": os.path.join(ROOT, "src", "lambdas", "drift_monitor.py"),
    "features.py": os.path.join(ROOT, "src", "ml", "features.py"),
}


def build_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for arcname, path in sorted(FILES.items()):
            info = zipfile.ZipInfo(arcname, date_time=(2020, 1, 1, 0, 0, 0))  # reproducible hash
            info.external_attr = 0o644 << 16
            with open(path, "rb") as fh:
                zf.writestr(info, fh.read(), compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def main() -> int:
    data = build_zip()
    digest = hashlib.sha256(data).hexdigest()[:16]
    key = f"artifacts/lambda/lambda-{digest}.zip"
    settings = config.get_settings()
    boto3.client("s3", region_name=settings.region).put_object(Bucket=settings.bucket, Key=key, Body=data)
    os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
    with open(os.path.join(ROOT, "build", "lambda.zip"), "wb") as fh:
        fh.write(data)
    print(f"Uploaded s3://{settings.bucket}/{key}", file=sys.stderr)
    print(key)  # stdout: consumed by the Makefile
    return 0


if __name__ == "__main__":
    sys.exit(main())
