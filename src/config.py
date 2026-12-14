"""Project-wide names and settings.

Every script reads its AWS resource names from here. Values come from, in order:

1. environment variables (handy in CI), then
2. the outputs of the ``<project>-core`` CloudFormation stack (``make infra``).

So after deploying the core stack you normally do not need to configure anything.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from typing import Dict

import boto3

PROJECT = os.environ.get("PROJECT_NAME", "fraud-mlops")
CORE_STACK = os.environ.get("CORE_STACK_NAME", f"{PROJECT}-core")
SERVING_STACK = os.environ.get("SERVING_STACK_NAME", f"{PROJECT}-serving")
PIPELINE_NAME = f"{PROJECT}-pipeline"

STAGES = ("staging", "prod")
ENDPOINT_NAMES: Dict[str, str] = {stage: f"{PROJECT}-{stage}" for stage in STAGES}
API_FUNCTION_NAMES: Dict[str, str] = {stage: f"{PROJECT}-api-{stage}" for stage in STAGES}
DRIFT_FUNCTION_NAME = f"{PROJECT}-drift-monitor"
ROLLBACK_ALARM_NAME = f"{PROJECT}-prod-5xx"

# S3 layout inside the artifact bucket.
RAW_DATA_PREFIX = "data/raw"  # versions/<id>/transactions.csv and latest/transactions.csv
INFERENCE_LOG_PREFIX = "inference-logs"  # <stage>/dt=YYYY-MM-DD/hour=HH/<uuid>.json
MONITORING_PREFIX = "monitoring"  # <stage>/baseline_profile.json, <stage>/reports/
METRIC_NAMESPACE = "FraudMLOps/Drift"


def region() -> str:
    return (
        os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
        or boto3.session.Session().region_name
        or "us-east-1"
    )


@functools.lru_cache(maxsize=4)
def stack_outputs(stack_name: str = CORE_STACK) -> Dict[str, str]:
    cfn = boto3.client("cloudformation", region_name=region())
    stacks = cfn.describe_stacks(StackName=stack_name)["Stacks"]
    return {o["OutputKey"]: o["OutputValue"] for o in stacks[0].get("Outputs", [])}


@dataclass(frozen=True)
class Settings:
    region: str
    bucket: str
    sagemaker_role_arn: str
    model_package_group: str
    alerts_topic_arn: str

    @property
    def account_id(self) -> str:
        return self.sagemaker_role_arn.split(":")[4]


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    env = os.environ
    needed = ("ARTIFACT_BUCKET", "SAGEMAKER_ROLE_ARN", "MODEL_PACKAGE_GROUP")
    outputs: Dict[str, str] = {} if all(k in env for k in needed) else stack_outputs()
    return Settings(
        region=region(),
        bucket=env.get("ARTIFACT_BUCKET") or outputs["ArtifactBucketName"],
        sagemaker_role_arn=env.get("SAGEMAKER_ROLE_ARN") or outputs["SageMakerExecutionRoleArn"],
        model_package_group=env.get("MODEL_PACKAGE_GROUP") or outputs["ModelPackageGroupName"],
        alerts_topic_arn=env.get("ALERTS_TOPIC_ARN") or outputs.get("AlertsTopicArn", ""),
    )
