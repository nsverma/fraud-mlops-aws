"""Create/update the SageMaker Pipeline and (optionally) start and wait for a run.

    python -m src.pipeline.run_pipeline                  # upsert + start, return immediately
    python -m src.pipeline.run_pipeline --wait           # ... and wait, exit 1 if it fails
    python -m src.pipeline.run_pipeline --tuning --wait  # use hyperparameter tuning
    python -m src.pipeline.run_pipeline --definition-only out.json   # no AWS calls except S3 upload of code

Used locally and by .github/workflows/train.yml.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import boto3

from src import config
from src.pipeline.pipeline import get_pipeline


def current_git_sha() -> str:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "local"


def print_steps(sm, execution_arn: str) -> None:
    steps = sm.list_pipeline_execution_steps(PipelineExecutionArn=execution_arn, SortOrder="Ascending")
    for step in steps["PipelineExecutionSteps"]:
        reason = step.get("FailureReason", "")
        print(f"  {step['StepName']:<32} {step['StepStatus']:<12} {reason}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tuning", action="store_true", help="use a hyperparameter tuning step")
    parser.add_argument("--wait", action="store_true", help="wait for the execution to finish")
    parser.add_argument("--no-start", action="store_true", help="only create/update the pipeline")
    parser.add_argument("--input-data-url", help="override the InputDataUrl parameter")
    parser.add_argument("--pr-auc-threshold", type=float, help="override the PrAucThreshold parameter")
    parser.add_argument("--training-instance-type", help="override TrainingInstanceType (e.g. ml.m5.xlarge)")
    parser.add_argument("--processing-instance-type", help="override ProcessingInstanceType")
    parser.add_argument("--definition-only", metavar="PATH", help="write the pipeline JSON to PATH and exit")
    parser.add_argument("--timeout-minutes", type=int, default=90)
    args = parser.parse_args(argv)

    settings = config.get_settings()
    git_sha = current_git_sha()
    pipeline = get_pipeline(
        region=settings.region,
        role=settings.sagemaker_role_arn,
        bucket=settings.bucket,
        model_package_group_name=settings.model_package_group,
        pipeline_name=config.PIPELINE_NAME,
        use_tuning=args.tuning,
        git_sha=git_sha,
    )

    if args.definition_only:
        with open(args.definition_only, "w") as fh:
            json.dump(json.loads(pipeline.definition()), fh, indent=2)
        print(f"Wrote pipeline definition to {args.definition_only}")
        return 0

    pipeline.upsert(
        role_arn=settings.sagemaker_role_arn,
        description=f"Fraud detection training pipeline (git {git_sha[:12]})",
        tags=[{"Key": "project", "Value": config.PROJECT}],
    )
    print(f"Pipeline {config.PIPELINE_NAME} created/updated (git {git_sha[:12]})")
    if args.no_start:
        return 0

    overrides = {}
    if args.input_data_url:
        overrides["InputDataUrl"] = args.input_data_url
    if args.pr_auc_threshold is not None:
        overrides["PrAucThreshold"] = args.pr_auc_threshold
    if args.training_instance_type:
        overrides["TrainingInstanceType"] = args.training_instance_type
    if args.processing_instance_type:
        overrides["ProcessingInstanceType"] = args.processing_instance_type
    execution = pipeline.start(parameters=overrides or None)
    arn = execution.arn
    print(f"Started execution: {arn}")
    print(
        f"Console: https://{settings.region}.console.aws.amazon.com/sagemaker/home?region={settings.region}"
        f"#/pipelines/{config.PIPELINE_NAME}"
    )
    if not args.wait:
        return 0

    sm = boto3.client("sagemaker", region_name=settings.region)
    deadline = time.time() + args.timeout_minutes * 60
    status = "Executing"
    while time.time() < deadline:
        status = sm.describe_pipeline_execution(PipelineExecutionArn=arn)["PipelineExecutionStatus"]
        if status in ("Succeeded", "Failed", "Stopped"):
            break
        print(f"  ... {status} ({time.strftime('%H:%M:%S')})")
        time.sleep(30)

    print(f"Execution finished with status: {status}")
    print_steps(sm, arn)
    if status != "Succeeded":
        return 1

    packages = sm.list_model_packages(
        ModelPackageGroupName=settings.model_package_group, SortBy="CreationTime", SortOrder="Descending", MaxResults=1
    )["ModelPackageSummaryList"]
    if packages:
        print(f"Registered model version: {packages[0]['ModelPackageArn']} ({packages[0]['ModelApprovalStatus']})")
        print("Next: review the metrics, then approve with `make approve` to trigger deployment.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
