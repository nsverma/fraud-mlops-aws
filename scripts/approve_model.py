"""Review and approve (or reject) a model version in the SageMaker Model Registry.

    python -m scripts.approve_model                    # latest pending version, asks for confirmation
    python -m scripts.approve_model --yes              # no prompt
    python -m scripts.approve_model --reject --comment "recall too low"
    python -m scripts.approve_model --model-package-arn arn:aws:sagemaker:...:model-package/fraud-mlops-models/7

Approving emits a "SageMaker Model Package State Change" event. If you set up the
GitHub integration, EventBridge turns that event into a GitHub repository_dispatch
and the deploy workflow starts (staging -> tests -> manual gate -> prod).
You can also approve in SageMaker Studio > Models > Model registry.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional
from urllib.parse import urlparse

import boto3

from src import config


def latest_package(sm, group: str, status: str) -> Optional[str]:
    resp = sm.list_model_packages(
        ModelPackageGroupName=group,
        ModelApprovalStatus=status,
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=1,
    )
    items = resp["ModelPackageSummaryList"]
    return items[0]["ModelPackageArn"] if items else None


def read_s3_json(s3, uri: str) -> dict:
    parsed = urlparse(uri)
    obj = s3.get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))
    return json.loads(obj["Body"].read())


def describe(sm, s3, arn: str) -> dict:
    pkg = sm.describe_model_package(ModelPackageName=arn)
    print(f"Model package : {arn}")
    print(f"Version       : {pkg.get('ModelPackageVersion')}")
    print(f"Status        : {pkg['ModelApprovalStatus']}")
    print(f"Created       : {pkg['CreationTime']}")
    for key, value in sorted(pkg.get("CustomerMetadataProperties", {}).items()):
        print(f"  {key:<22}: {value}")
    stats_uri = pkg.get("ModelMetrics", {}).get("ModelQuality", {}).get("Statistics", {}).get("S3Uri")
    if stats_uri:
        report = read_s3_json(s3, stats_uri)
        metrics = report["binary_classification_metrics"]
        print(f"Test-set metrics ({report.get('test_frauds')} frauds in {report.get('test_rows')} transactions):")
        for name in ("pr_auc", "auc", "precision", "recall", "f1"):
            print(f"  {name:<10} {metrics[name]['value']:.4f}")
        cm = metrics["confusion_matrix"]
        print(f"  confusion  TN={cm['0']['0']} FP={cm['0']['1']} FN={cm['1']['0']} TP={cm['1']['1']}")
        print(f"  decision threshold {report.get('decision_threshold', 0.5):.4f} ({report.get('threshold_selection')})")
    return pkg


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-package-arn")
    parser.add_argument("--reject", action="store_true")
    parser.add_argument("--comment", default="")
    parser.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = parser.parse_args(argv)

    settings = config.get_settings()
    sm = boto3.client("sagemaker", region_name=settings.region)
    s3 = boto3.client("s3", region_name=settings.region)

    arn = args.model_package_arn or latest_package(sm, settings.model_package_group, "PendingManualApproval")
    if not arn:
        print("No model version is waiting for approval. Run the pipeline first (make pipeline).")
        return 1
    describe(sm, s3, arn)

    new_status = "Rejected" if args.reject else "Approved"
    if not args.yes:
        answer = input(f"\nSet status to {new_status}? [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            print("Nothing changed.")
            return 1
    sm.update_model_package(
        ModelPackageArn=arn,
        ModelApprovalStatus=new_status,
        ApprovalDescription=args.comment or f"{new_status} via scripts/approve_model.py",
    )
    print(f"{arn} -> {new_status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
