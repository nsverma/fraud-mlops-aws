"""Deploy an approved model version to the staging or production endpoint.

    python -m scripts.deploy --stage staging                     # latest Approved version
    python -m scripts.deploy --stage prod --model-package-arn arn:aws:sagemaker:...:model-package/fraud-mlops-models/7

staging  -> SageMaker Serverless Inference (scales to zero, costs nothing when idle)
prod     -> real-time endpoint on an instance; updates use a blue/green deployment
            with automatic rollback if the 5XX alarm fires during the baking period

After the endpoint is InService the script also:
* tags the endpoint with the model package ARN and version,
* copies the model's baseline profile to s3://<bucket>/monitoring/<stage>/baseline_profile.json
  so the drift monitor compares live traffic with the data THIS model was trained on,
* records the deployment, including the model's decision threshold, in
  s3://<bucket>/deployments/<stage>/current.json (the scoring API reads it),
* deletes old models/endpoint configs of the stage (keeps the newest 3).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError

from src import config

KEEP_OLD_VERSIONS = 3


def resolve_package(sm, group: str, arn: str | None) -> str:
    if arn:
        return arn
    items = sm.list_model_packages(
        ModelPackageGroupName=group,
        ModelApprovalStatus="Approved",
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=1,
    )["ModelPackageSummaryList"]
    if not items:
        raise SystemExit("No Approved model version found. Approve one first (make approve).")
    return items[0]["ModelPackageArn"]


def endpoint_exists(sm, name: str) -> bool:
    try:
        sm.describe_endpoint(EndpointName=name)
        return True
    except ClientError as exc:
        if "Could not find endpoint" in str(exc) or exc.response["Error"]["Code"] == "ValidationException":
            return False
        raise


def ensure_rollback_alarm(cw, endpoint: str, topic_arn: str) -> None:
    """Alarm used by blue/green deployment guardrails to auto-roll back a bad release."""
    cw.put_metric_alarm(
        AlarmName=config.ROLLBACK_ALARM_NAME,
        AlarmDescription=f"5XX errors on {endpoint}; triggers automatic rollback during deployments",
        Namespace="AWS/SageMaker",
        MetricName="Invocation5XXErrors",
        Dimensions=[{"Name": "EndpointName", "Value": endpoint}, {"Name": "VariantName", "Value": "AllTraffic"}],
        Statistic="Sum",
        Period=60,
        EvaluationPeriods=1,
        Threshold=1,
        ComparisonOperator="GreaterThanOrEqualToThreshold",
        TreatMissingData="notBreaching",
        AlarmActions=[topic_arn] if topic_arn else [],
    )


def copy_baseline(s3, pkg: dict, bucket: str, stage: str) -> str | None:
    uri = pkg.get("CustomerMetadataProperties", {}).get("baseline_profile_uri")
    if not uri:
        print("WARNING: model package has no baseline_profile_uri; drift monitoring will be skipped.")
        return None
    src = urlparse(uri)
    dest_key = f"{config.MONITORING_PREFIX}/{stage}/baseline_profile.json"
    s3.copy_object(Bucket=bucket, Key=dest_key, CopySource={"Bucket": src.netloc, "Key": src.path.lstrip("/")})
    return f"s3://{bucket}/{dest_key}"


def decision_threshold(s3, pkg: dict) -> float:
    """The threshold chosen on validation by evaluate.py, stored with the model's metrics."""
    uri = pkg.get("ModelMetrics", {}).get("ModelQuality", {}).get("Statistics", {}).get("S3Uri")
    if not uri:
        print("WARNING: model package has no evaluation report; using threshold 0.5")
        return 0.5
    parsed = urlparse(uri)
    report = json.loads(s3.get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))["Body"].read())
    return float(report.get("decision_threshold", 0.5))


def cleanup_old(sm, stage: str, in_use_config: str) -> None:
    prefix = f"{config.PROJECT}-{stage}-v"
    configs = sm.list_endpoint_configs(NameContains=prefix, SortBy="CreationTime", SortOrder="Descending")
    for cfg in configs["EndpointConfigs"][KEEP_OLD_VERSIONS:]:
        name = cfg["EndpointConfigName"]
        if name == in_use_config:
            continue
        print(f"  deleting old endpoint config + model {name}")
        try:
            sm.delete_endpoint_config(EndpointConfigName=name)
            sm.delete_model(ModelName=name)
        except ClientError as exc:
            print(f"  (skip) {exc}")


def write_github_output(**values: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as fh:
            for key, value in values.items():
                fh.write(f"{key}={value}\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=config.STAGES, required=True)
    parser.add_argument("--model-package-arn", default=os.environ.get("MODEL_PACKAGE_ARN") or None)
    parser.add_argument("--instance-type", default="ml.t2.medium", help="prod instance type")
    parser.add_argument("--instance-count", type=int, default=1)
    parser.add_argument("--serverless-memory-mb", type=int, default=2048, help="staging memory")
    parser.add_argument("--no-blue-green", action="store_true", help="plain update for prod")
    args = parser.parse_args(argv)

    settings = config.get_settings()
    sm = boto3.client("sagemaker", region_name=settings.region)
    s3 = boto3.client("s3", region_name=settings.region)
    cw = boto3.client("cloudwatch", region_name=settings.region)

    arn = resolve_package(sm, settings.model_package_group, args.model_package_arn)
    pkg = sm.describe_model_package(ModelPackageName=arn)
    if pkg["ModelApprovalStatus"] != "Approved":
        raise SystemExit(f"{arn} is {pkg['ModelApprovalStatus']}, only Approved versions can be deployed.")
    version = pkg.get("ModelPackageVersion", 0)
    endpoint = config.ENDPOINT_NAMES[args.stage]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    name = f"{config.PROJECT}-{args.stage}-v{version}-{stamp}"  # model + endpoint config name
    tags = [
        {"Key": "project", "Value": config.PROJECT},
        {"Key": "stage", "Value": args.stage},
        {"Key": "model_package_version", "Value": str(version)},
    ]
    print(f"Deploying model version {version} to {endpoint} ({args.stage})")

    sm.create_model(
        ModelName=name,
        ExecutionRoleArn=settings.sagemaker_role_arn,
        PrimaryContainer={"ModelPackageName": arn},
        Tags=tags,
    )

    variant = {"VariantName": "AllTraffic", "ModelName": name}
    if args.stage == "staging":
        variant["ServerlessConfig"] = {"MemorySizeInMB": args.serverless_memory_mb, "MaxConcurrency": 5}
    else:
        variant.update(InstanceType=args.instance_type, InitialInstanceCount=args.instance_count)
    sm.create_endpoint_config(EndpointConfigName=name, ProductionVariants=[variant], Tags=tags)

    if not endpoint_exists(sm, endpoint):
        print(f"  creating endpoint {endpoint} (first deployment, ~5-10 min)")
        sm.create_endpoint(EndpointName=endpoint, EndpointConfigName=name, Tags=tags)
    elif args.stage == "prod" and not args.no_blue_green:
        print("  blue/green update with auto-rollback on 5XX (~10-15 min incl. 5 min baking)")
        ensure_rollback_alarm(cw, endpoint, settings.alerts_topic_arn)
        sm.update_endpoint(
            EndpointName=endpoint,
            EndpointConfigName=name,
            DeploymentConfig={
                "BlueGreenUpdatePolicy": {
                    "TrafficRoutingConfiguration": {"Type": "ALL_AT_ONCE", "WaitIntervalInSeconds": 0},
                    "TerminationWaitInSeconds": 300,  # baking period: old fleet kept for rollback
                    "MaximumExecutionTimeoutInSeconds": 3600,
                },
                "AutoRollbackConfiguration": {"Alarms": [{"AlarmName": config.ROLLBACK_ALARM_NAME}]},
            },
        )
    else:
        print(f"  updating endpoint {endpoint}")
        sm.update_endpoint(EndpointName=endpoint, EndpointConfigName=name)

    time.sleep(5)
    sm.get_waiter("endpoint_in_service").wait(EndpointName=endpoint, WaiterConfig={"Delay": 30, "MaxAttempts": 80})
    live = sm.describe_endpoint(EndpointName=endpoint)
    if live["EndpointConfigName"] != name:
        raise SystemExit(f"Deployment rolled back: {endpoint} still serves {live['EndpointConfigName']}")
    sm.add_tags(
        ResourceArn=live["EndpointArn"],
        Tags=tags + [{"Key": "model_package_arn", "Value": arn[-256:]}],
    )
    print(f"  {endpoint} is InService with model version {version}")

    if args.stage == "prod":
        ensure_rollback_alarm(cw, endpoint, settings.alerts_topic_arn)
    baseline = copy_baseline(s3, pkg, settings.bucket, args.stage)
    record = {
        "decision_threshold": decision_threshold(s3, pkg),
        "deployed_at": datetime.now(timezone.utc).isoformat(),
        "stage": args.stage,
        "endpoint": endpoint,
        "endpoint_config": name,
        "model_package_arn": arn,
        "model_package_version": version,
        "baseline_profile": baseline,
        "git_sha": os.environ.get("GITHUB_SHA", "local"),
    }
    body = json.dumps(record, indent=2)
    s3.put_object(Bucket=settings.bucket, Key=f"deployments/{args.stage}/current.json", Body=body)
    s3.put_object(Bucket=settings.bucket, Key=f"deployments/{args.stage}/history/{stamp}-v{version}.json", Body=body)
    cleanup_old(sm, args.stage, name)
    write_github_output(model_package_arn=arn, model_package_version=str(version))
    print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
