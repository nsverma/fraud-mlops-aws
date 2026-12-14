"""SageMaker Pipeline definition: the "machine learning pipeline" lane.

    PreprocessData ──► TrainModel (or TuneModel) ──► EvaluateModel ──► CheckPrAucThreshold
                                                                          ├─ pass ─► RegisterModel
                                                                          └─ fail ─► PrAucBelowThreshold

Written for the SageMaker Python SDK v2 (``pip install "sagemaker>=2.232,<3"``).
See the documentation's platform notes for why v2 is pinned.
"""

from __future__ import annotations

import os
from typing import Optional

import boto3
from sagemaker import image_uris
from sagemaker.estimator import Estimator
from sagemaker.inputs import TrainingInput
from sagemaker.model import Model
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import FrameworkProcessor, ProcessingInput, ProcessingOutput, ScriptProcessor
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.tuner import ContinuousParameter, HyperparameterTuner, IntegerParameter
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.execution_variables import ExecutionVariables
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import ParameterFloat, ParameterInteger, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import ProcessingStep, TrainingStep, TuningStep

from src.pipeline.hyperparameters import DEFAULT_HYPERPARAMETERS, PR_AUC_GATE

ML_SRC_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "ml"))

SKLEARN_FRAMEWORK_VERSION = "1.2-1"
XGBOOST_VERSION = "1.7-1"


def get_pipeline(
    region: str,
    role: str,
    bucket: str,
    model_package_group_name: str,
    pipeline_name: str,
    use_tuning: bool = False,
    git_sha: str = "local",
    sagemaker_session: Optional[PipelineSession] = None,
) -> Pipeline:
    """Build (but do not create or start) the training pipeline."""
    session = sagemaker_session or PipelineSession(
        boto_session=boto3.Session(region_name=region), default_bucket=bucket
    )
    s3_root = f"s3://{bucket}/pipeline"

    def execution_path(*parts: str) -> Join:
        """s3://<bucket>/pipeline/<execution-id>/<parts...> so every run is kept separately."""
        return Join(on="/", values=[s3_root, ExecutionVariables.PIPELINE_EXECUTION_ID, *parts])

    # ----- Parameters (can be overridden per execution) ---------------------
    input_data = ParameterString("InputDataUrl", default_value=f"s3://{bucket}/data/raw/latest/")
    processing_instance_type = ParameterString("ProcessingInstanceType", default_value="ml.m5.large")
    training_instance_type = ParameterString("TrainingInstanceType", default_value="ml.m5.large")
    pr_auc_threshold = ParameterFloat("PrAucThreshold", default_value=PR_AUC_GATE)
    approval_status = ParameterString("ModelApprovalStatus", default_value="PendingManualApproval")
    max_tuning_jobs = ParameterInteger("MaxTuningJobs", default_value=6)
    parameters = [input_data, processing_instance_type, training_instance_type, pr_auc_threshold, approval_status]
    if use_tuning:
        parameters.append(max_tuning_jobs)

    # ----- 1. Data validation + cleaning + feature engineering + split ------
    preprocessor = FrameworkProcessor(
        estimator_cls=SKLearn,
        framework_version=SKLEARN_FRAMEWORK_VERSION,
        role=role,
        instance_type=processing_instance_type,
        instance_count=1,
        base_job_name=f"{pipeline_name}-preprocess",
        sagemaker_session=session,
    )
    preprocess_outputs = [
        ProcessingOutput(
            output_name=name,
            source=f"/opt/ml/processing/{name}",
            destination=execution_path("data", name),
        )
        for name in ("train", "validation", "test", "baseline", "reports")
    ]
    step_preprocess = ProcessingStep(
        name="PreprocessData",
        step_args=preprocessor.run(
            code="preprocess.py",
            source_dir=ML_SRC_DIR,  # ships features.py alongside preprocess.py
            inputs=[ProcessingInput(input_name="raw", source=input_data, destination="/opt/ml/processing/input")],
            outputs=preprocess_outputs,
            arguments=["--min-rows", "1000", "--split", "time"],
        ),
    )
    outputs = step_preprocess.properties.ProcessingOutputConfig.Outputs

    # ----- 2. Train (or tune) built-in XGBoost ------------------------------
    xgb_image = image_uris.retrieve(framework="xgboost", region=region, version=XGBOOST_VERSION)
    estimator = Estimator(
        image_uri=xgb_image,
        role=role,
        instance_type=training_instance_type,
        instance_count=1,
        output_path=f"{s3_root}/models",
        base_job_name=f"{pipeline_name}-train",
        sagemaker_session=session,
    )
    estimator.set_hyperparameters(**DEFAULT_HYPERPARAMETERS)
    train_inputs = {
        "train": TrainingInput(s3_data=outputs["train"].S3Output.S3Uri, content_type="text/csv"),
        "validation": TrainingInput(s3_data=outputs["validation"].S3Output.S3Uri, content_type="text/csv"),
    }

    if use_tuning:
        tuner = HyperparameterTuner(
            estimator=estimator,
            objective_metric_name="validation:aucpr",
            objective_type="Maximize",
            hyperparameter_ranges={
                "eta": ContinuousParameter(0.02, 0.3),
                "max_depth": IntegerParameter(3, 8),
                "min_child_weight": ContinuousParameter(1, 10),
                "subsample": ContinuousParameter(0.6, 1.0),
                "scale_pos_weight": ContinuousParameter(1.0, 50.0, scaling_type="Logarithmic"),
            },
            max_jobs=max_tuning_jobs,
            max_parallel_jobs=2,
            base_tuning_job_name="fraud-tune",
        )
        step_train = TuningStep(name="TuneModel", step_args=tuner.fit(inputs=train_inputs))
        model_data = step_train.get_top_model_s3_uri(top_k=0, s3_bucket=bucket, prefix="pipeline/models")
    else:
        step_train = TrainingStep(name="TrainModel", step_args=estimator.fit(inputs=train_inputs))
        model_data = step_train.properties.ModelArtifacts.S3ModelArtifacts

    # ----- 3. Choose a threshold on validation, evaluate on the later test split
    evaluator = ScriptProcessor(
        image_uri=xgb_image,
        command=["python3"],
        role=role,
        instance_type=processing_instance_type,
        instance_count=1,
        base_job_name=f"{pipeline_name}-evaluate",
        sagemaker_session=session,
    )
    evaluation_report = PropertyFile(name="EvaluationReport", output_name="evaluation", path="evaluation.json")
    step_evaluate = ProcessingStep(
        name="EvaluateModel",
        step_args=evaluator.run(
            code=os.path.join(ML_SRC_DIR, "evaluate.py"),
            inputs=[
                ProcessingInput(source=model_data, destination="/opt/ml/processing/model"),
                ProcessingInput(
                    source=outputs["validation"].S3Output.S3Uri, destination="/opt/ml/processing/validation"
                ),
                ProcessingInput(source=outputs["test"].S3Output.S3Uri, destination="/opt/ml/processing/test"),
            ],
            outputs=[
                ProcessingOutput(
                    output_name="evaluation",
                    source="/opt/ml/processing/evaluation",
                    destination=execution_path("evaluation"),
                )
            ],
        ),
        property_files=[evaluation_report],
    )
    evaluation_output = step_evaluate.properties.ProcessingOutputConfig.Outputs["evaluation"]
    evaluation_uri = Join(on="/", values=[evaluation_output.S3Output.S3Uri, "evaluation.json"])

    # ----- 4. Register in the Model Registry (only if the gate passes) ------
    model = Model(image_uri=xgb_image, model_data=model_data, role=role, sagemaker_session=session)
    step_register = ModelStep(
        name="RegisterModel",
        step_args=model.register(
            content_types=["text/csv"],
            response_types=["text/csv"],
            inference_instances=["ml.t2.medium", "ml.m5.large", "ml.m5.xlarge"],
            transform_instances=["ml.m5.large"],
            model_package_group_name=model_package_group_name,
            approval_status=approval_status,
            model_metrics=ModelMetrics(
                model_statistics=MetricsSource(s3_uri=evaluation_uri, content_type="application/json")
            ),
            customer_metadata_properties={
                "git_sha": git_sha,
                "pipeline_execution_id": ExecutionVariables.PIPELINE_EXECUTION_ID,
                "baseline_profile_uri": Join(
                    on="/", values=[outputs["baseline"].S3Output.S3Uri, "baseline_profile.json"]
                ),
                "data_manifest_uri": Join(on="/", values=[outputs["reports"].S3Output.S3Uri, "data_manifest.json"]),
                "training_input": input_data,
            },
            description=f"Credit card fraud XGBoost classifier (git {git_sha[:12]})",
        ),
    )

    step_fail = FailStep(
        name="PrAucBelowThreshold",
        error_message=Join(on=" ", values=["Model PR-AUC on the test set is below the threshold of", pr_auc_threshold]),
    )

    step_gate = ConditionStep(
        name="CheckPrAucThreshold",
        conditions=[
            ConditionGreaterThanOrEqualTo(
                left=JsonGet(
                    step_name=step_evaluate.name,
                    property_file=evaluation_report,
                    json_path="binary_classification_metrics.pr_auc.value",
                ),
                right=pr_auc_threshold,
            )
        ],
        if_steps=[step_register],
        else_steps=[step_fail],
    )

    return Pipeline(
        name=pipeline_name,
        parameters=parameters,
        steps=[step_preprocess, step_train, step_evaluate, step_gate],
        sagemaker_session=session,
    )
