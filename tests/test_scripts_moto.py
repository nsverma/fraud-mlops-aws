"""Exercise the operational scripts against moto's fake AWS.

These catch wrong boto3 call shapes (parameter names, missing fields) in the
upload / approve / deploy / package scripts without an AWS account. moto does
not implement UpdateEndpoint, so the blue/green update path is only covered by
the real deploy workflow.
"""

import io
import json
import zipfile

import boto3
import pytest
from moto import mock_aws

from src import config

BUCKET = "test-artifacts"
GROUP = "fraud-mlops-models"


@pytest.fixture
def aws(monkeypatch):
    monkeypatch.setenv("ARTIFACT_BUCKET", BUCKET)
    monkeypatch.setenv("SAGEMAKER_ROLE_ARN", "arn:aws:iam::123456789012:role/fraud-mlops-sagemaker-execution")
    monkeypatch.setenv("MODEL_PACKAGE_GROUP", GROUP)
    monkeypatch.setenv("ALERTS_TOPIC_ARN", "")
    config.get_settings.cache_clear()
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        sm = boto3.client("sagemaker", region_name="us-east-1")
        s3.create_bucket(Bucket=BUCKET)
        sm.create_model_package_group(ModelPackageGroupName=GROUP)
        yield s3, sm
    config.get_settings.cache_clear()


def register_fake_model(s3, sm, status="PendingManualApproval"):
    metrics = {n: {"value": 0.8, "standard_deviation": "NaN"} for n in ("pr_auc", "auc", "precision", "recall", "f1")}
    metrics["confusion_matrix"] = {"0": {"0": 42000, "1": 8}, "1": {"0": 15, "1": 60}}
    report = {
        "binary_classification_metrics": metrics,
        "decision_threshold": 0.37,
        "threshold_selection": "maximum F1 on the validation split",
        "test_rows": 42083,
        "test_frauds": 75,
    }
    s3.put_object(Bucket=BUCKET, Key="pipeline/exec-1/evaluation/evaluation.json", Body=json.dumps(report))
    return sm.create_model_package(
        ModelPackageGroupName=GROUP,
        ModelApprovalStatus=status,
        InferenceSpecification={
            "Containers": [
                {
                    "Image": "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1",
                    "ModelDataUrl": f"s3://{BUCKET}/pipeline/models/job/output/model.tar.gz",
                }
            ],
            "SupportedContentTypes": ["text/csv"],
            "SupportedResponseMIMETypes": ["text/csv"],
        },
        ModelMetrics={
            "ModelQuality": {
                "Statistics": {
                    "ContentType": "application/json",
                    "S3Uri": f"s3://{BUCKET}/pipeline/exec-1/evaluation/evaluation.json",
                }
            }
        },
        CustomerMetadataProperties={
            "baseline_profile_uri": f"s3://{BUCKET}/pipeline/exec-1/data/baseline/baseline_profile.json",
            "git_sha": "abc123",
        },
    )["ModelPackageArn"]


def test_upload_data_creates_immutable_version_and_latest(aws):
    from scripts import upload_data

    s3, _ = aws
    assert upload_data.main(["--generate", "--rows", "4000", "--fraud-rate", "0.005", "--version", "v1"]) == 0
    assert upload_data.main(["--generate", "--rows", "5000", "--version", "v2", "--drift"]) == 0
    keys = {o["Key"] for o in s3.list_objects_v2(Bucket=BUCKET)["Contents"]}
    assert {
        "data/raw/versions/v1/transactions.csv",
        "data/raw/versions/v2/transactions.csv",
        "data/raw/latest/transactions.csv",
        "data/raw/latest/_manifest.json",
    } <= keys
    v1 = json.loads(s3.get_object(Bucket=BUCKET, Key="data/raw/versions/v1/_manifest.json")["Body"].read())
    assert v1["frauds"] >= 20 and v1["source"]["drift"] is False
    latest = json.loads(s3.get_object(Bucket=BUCKET, Key="data/raw/latest/_manifest.json")["Body"].read())
    assert latest["version"] == "v2" and latest["source"]["drift"] is True
    assert len(latest["sha256"]) == 64


def test_approve_then_deploy_staging_and_prod(aws):
    from scripts import approve_model, deploy

    s3, sm = aws
    arn = register_fake_model(s3, sm)
    with pytest.raises(SystemExit):  # nothing approved yet
        deploy.main(["--stage", "staging"])

    assert approve_model.main(["--yes"]) == 0
    assert sm.describe_model_package(ModelPackageName=arn)["ModelApprovalStatus"] == "Approved"

    assert deploy.main(["--stage", "staging"]) == 0
    assert deploy.main(["--stage", "prod"]) == 0

    staging = sm.describe_endpoint(EndpointName="fraud-mlops-staging")
    prod = sm.describe_endpoint(EndpointName="fraud-mlops-prod")
    staging_cfg = sm.describe_endpoint_config(EndpointConfigName=staging["EndpointConfigName"])
    prod_cfg = sm.describe_endpoint_config(EndpointConfigName=prod["EndpointConfigName"])
    assert "ServerlessConfig" in staging_cfg["ProductionVariants"][0]
    assert prod_cfg["ProductionVariants"][0]["InstanceType"] == "ml.t2.medium"

    record = json.loads(s3.get_object(Bucket=BUCKET, Key="deployments/prod/current.json")["Body"].read())
    assert record["model_package_arn"] == arn and record["model_package_version"] == 1
    assert record["decision_threshold"] == 0.37  # travels from evaluation.json to the API
    alarms = boto3.client("cloudwatch", region_name="us-east-1").describe_alarms()["MetricAlarms"]
    assert [a["AlarmName"] for a in alarms] == [config.ROLLBACK_ALARM_NAME]


def test_unapproved_version_cannot_be_deployed(aws):
    from scripts import deploy

    s3, sm = aws
    arn = register_fake_model(s3, sm, status="Rejected")
    with pytest.raises(SystemExit, match="only Approved"):
        deploy.main(["--stage", "staging", "--model-package-arn", arn])


def test_copy_baseline_points_drift_monitor_at_the_models_training_data(aws):
    from scripts import deploy

    s3, _ = aws
    s3.put_object(Bucket=BUCKET, Key="pipeline/exec-1/data/baseline/baseline_profile.json", Body=b'{"n_rows": 7}')
    pkg = {
        "CustomerMetadataProperties": {
            "baseline_profile_uri": f"s3://{BUCKET}/pipeline/exec-1/data/baseline/baseline_profile.json"
        }
    }
    dest = deploy.copy_baseline(s3, pkg, BUCKET, "prod")
    assert dest == f"s3://{BUCKET}/monitoring/prod/baseline_profile.json"
    body = s3.get_object(Bucket=BUCKET, Key="monitoring/prod/baseline_profile.json")["Body"].read()
    assert json.loads(body) == {"n_rows": 7}


def test_package_lambdas_zip_is_self_contained(aws):
    from scripts import package_lambdas

    s3, _ = aws
    assert package_lambdas.main() == 0
    key = next(o["Key"] for o in s3.list_objects_v2(Bucket=BUCKET, Prefix="artifacts/lambda/")["Contents"])
    data = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        assert sorted(zf.namelist()) == ["drift_monitor.py", "features.py", "inference_api.py"]
    assert package_lambdas.build_zip() == data  # reproducible: same code, same key


def test_run_pipeline_definition_only(aws, tmp_path):
    from src.pipeline import run_pipeline

    out = tmp_path / "definition.json"
    assert run_pipeline.main(["--definition-only", str(out)]) == 0
    definition = json.loads(out.read_text())
    assert [s["Name"] for s in definition["Steps"]][0] == "PreprocessData"
