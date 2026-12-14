"""Build the SageMaker Pipeline definition offline (moto fakes S3) and check its shape.

Catches SDK misuse, wrong step wiring and a ConditionStep that reads a JSON path
evaluate.py never writes - all before anything is deployed.
"""

import io
import json
import tarfile

import boto3
import pytest
from moto import mock_aws

BUCKET = "test-artifacts"
ROLE = "arn:aws:iam::123456789012:role/fraud-mlops-sagemaker-execution"


@pytest.fixture(scope="module", params=[False, True], ids=["training", "tuning"])
def built(request):
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket=BUCKET)
        from sagemaker.workflow.pipeline_context import PipelineSession

        from src.pipeline.pipeline import get_pipeline

        session = PipelineSession(boto_session=boto3.Session(region_name="us-east-1"), default_bucket=BUCKET)
        pipeline = get_pipeline(
            region="us-east-1",
            role=ROLE,
            bucket=BUCKET,
            model_package_group_name="fraud-mlops-models",
            pipeline_name="fraud-mlops-pipeline",
            use_tuning=request.param,
            git_sha="0123456789abcdef",
            sagemaker_session=session,
        )
        definition = json.loads(pipeline.definition())
        objects = {o["Key"]: o for o in s3.list_objects_v2(Bucket=BUCKET).get("Contents", [])}
        tarball = next(k for k in objects if k.endswith("sourcedir.tar.gz"))
        code = s3.get_object(Bucket=BUCKET, Key=tarball)["Body"].read()
        yield request.param, definition, code


def steps_by_name(definition):
    return {s["Name"]: s for s in definition["Steps"]}


def test_top_level_steps(built):
    tuning, definition, _ = built
    train = "TuneModel" if tuning else "TrainModel"
    assert list(steps_by_name(definition)) == ["PreprocessData", train, "EvaluateModel", "CheckPrAucThreshold"]


def test_parameters(built):
    tuning, definition, _ = built
    names = {p["Name"]: p for p in definition["Parameters"]}
    assert names["PrAucThreshold"]["DefaultValue"] == 0.60
    assert names["ModelApprovalStatus"]["DefaultValue"] == "PendingManualApproval"
    assert names["InputDataUrl"]["DefaultValue"] == f"s3://{BUCKET}/data/raw/latest/"
    assert ("MaxTuningJobs" in names) == tuning


def test_quality_gate_reads_what_evaluate_writes(built):
    _, definition, _ = built
    gate = steps_by_name(definition)["CheckPrAucThreshold"]
    condition = gate["Arguments"]["Conditions"][0]
    assert condition["Type"] == "GreaterThanOrEqualTo"
    assert condition["LeftValue"]["Std:JsonGet"]["Path"] == "binary_classification_metrics.pr_auc.value"
    if_steps = [s["Type"] for s in gate["Arguments"]["IfSteps"]]
    else_steps = [s["Type"] for s in gate["Arguments"]["ElseSteps"]]
    assert if_steps == ["RegisterModel"]
    assert else_steps == ["Fail"]


def test_register_step_links_lineage(built):
    _, definition, _ = built
    register = steps_by_name(definition)["CheckPrAucThreshold"]["Arguments"]["IfSteps"][0]["Arguments"]
    assert register["ModelPackageGroupName"] == "fraud-mlops-models"
    meta = register["CustomerMetadataProperties"]
    assert meta["git_sha"] == "0123456789abcdef"
    assert {"baseline_profile_uri", "data_manifest_uri", "pipeline_execution_id", "training_input"} <= set(meta)
    assert register["InferenceSpecification"]["SupportedContentTypes"] == ["text/csv"]


def test_preprocess_ships_shared_features_module(built):
    _, _, code = built
    with tarfile.open(fileobj=io.BytesIO(code)) as tar:
        names = {n.split("/")[-1] for n in tar.getnames()}
    assert {"preprocess.py", "features.py"} <= names


def test_training_uses_xgboost_and_processing_outputs(built):
    tuning, definition, _ = built
    steps = steps_by_name(definition)
    train = steps["TuneModel" if tuning else "TrainModel"]["Arguments"]
    job = train["TrainingJobDefinition"] if tuning else train
    image = job["AlgorithmSpecification"]["TrainingImage"]
    assert "xgboost" in image and "1.7-1" in image
    channels = {c["ChannelName"]: c for c in job["InputDataConfig"]}
    assert set(channels) == {"train", "validation"}
    assert "PreprocessData" in json.dumps(channels["train"])


def test_preprocess_splits_by_time_and_evaluate_sees_validation(built):
    _, definition, _ = built
    steps = steps_by_name(definition)
    assert steps["PreprocessData"]["Arguments"]["AppSpecification"]["ContainerArguments"][-2:] == ["--split", "time"]
    destinations = [i["S3Input"]["LocalPath"] for i in steps["EvaluateModel"]["Arguments"]["ProcessingInputs"]]
    assert "/opt/ml/processing/validation" in destinations and "/opt/ml/processing/test" in destinations


def test_training_optimises_pr_auc(built):
    tuning, definition, _ = built
    steps = steps_by_name(definition)
    if tuning:
        config = steps["TuneModel"]["Arguments"]["HyperParameterTuningJobConfig"]
        assert config["HyperParameterTuningJobObjective"]["MetricName"] == "validation:aucpr"
    else:
        assert steps["TrainModel"]["Arguments"]["HyperParameters"]["eval_metric"] == "aucpr"
