"""Delete everything this project created, to stop all charges.

    python -m scripts.teardown              # asks for confirmation
    python -m scripts.teardown --yes
    python -m scripts.teardown --keep-core  # remove endpoints/serving only, keep bucket + registry
    python -m scripts.teardown --keep-app   # keep the demo app hosted on AWS (it still bills hourly)

Order matters: the hosted demo app first (independent of the rest), then endpoints and models, then
the serving stack, then the pipeline and model versions, then the (versioned) bucket contents, then
the core stack.
"""

from __future__ import annotations

import argparse
import sys

import boto3
from botocore.exceptions import ClientError

from src import config


def safe(action: str, fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
        print(f"  deleted {action}")
    except ClientError as exc:
        code = exc.response["Error"]["Code"]
        print(f"  skip {action}: {code}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--keep-core", action="store_true")
    parser.add_argument("--keep-app", action="store_true", help="keep the demo app hosted on AWS")
    args = parser.parse_args(argv)

    region = config.region()
    if not args.yes:
        answer = input(f"Delete all '{config.PROJECT}' resources in {region}? [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            return 1

    sm = boto3.client("sagemaker", region_name=region)
    cfn = boto3.client("cloudformation", region_name=region)
    cw = boto3.client("cloudwatch", region_name=region)

    if not args.keep_app:
        print("Demo app on AWS")
        from scripts import deploy_app

        try:
            deploy_app.delete()
        except ClientError as exc:
            print(f"  skip {deploy_app.STACK}: {exc.response['Error']['Code']}")

    print("Endpoints")
    for endpoint in config.ENDPOINT_NAMES.values():
        safe(endpoint, sm.delete_endpoint, EndpointName=endpoint)
    for stage in config.STAGES:
        prefix = f"{config.PROJECT}-{stage}-v"
        for cfg in sm.list_endpoint_configs(NameContains=prefix, MaxResults=100)["EndpointConfigs"]:
            safe(cfg["EndpointConfigName"], sm.delete_endpoint_config, EndpointConfigName=cfg["EndpointConfigName"])
        for model in sm.list_models(NameContains=prefix, MaxResults=100)["Models"]:
            safe(model["ModelName"], sm.delete_model, ModelName=model["ModelName"])
    safe(config.ROLLBACK_ALARM_NAME, cw.delete_alarms, AlarmNames=[config.ROLLBACK_ALARM_NAME])

    print("Serving stack")
    safe(config.SERVING_STACK, cfn.delete_stack, StackName=config.SERVING_STACK)
    cfn.get_waiter("stack_delete_complete").wait(StackName=config.SERVING_STACK)

    if args.keep_core:
        return 0

    try:
        settings = config.get_settings()
    except ClientError:
        print(f"Core stack {config.CORE_STACK} not found: nothing more to delete.")
        return 0
    print("Pipeline and model versions")
    safe(config.PIPELINE_NAME, sm.delete_pipeline, PipelineName=config.PIPELINE_NAME)
    paginator = sm.get_paginator("list_model_packages")
    for page in paginator.paginate(ModelPackageGroupName=settings.model_package_group):
        for pkg in page["ModelPackageSummaryList"]:
            safe(pkg["ModelPackageArn"], sm.delete_model_package, ModelPackageName=pkg["ModelPackageArn"])

    print(f"Bucket s3://{settings.bucket} (all object versions)")
    bucket = boto3.resource("s3", region_name=region).Bucket(settings.bucket)
    try:
        bucket.object_versions.delete()
        print("  emptied")
    except ClientError as exc:
        print(f"  skip: {exc}")

    print("Core stack")
    safe(config.CORE_STACK, cfn.delete_stack, StackName=config.CORE_STACK)
    cfn.get_waiter("stack_delete_complete").wait(StackName=config.CORE_STACK)
    print("Done. Check the Billing console in a day to confirm nothing is left running.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
