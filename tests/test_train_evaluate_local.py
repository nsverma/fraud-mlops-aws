"""Train XGBoost locally with the pipeline's hyperparameters and run evaluate.py.

Proves, without AWS, that (a) the data is learnable to the quality gate,
(b) evaluate.py reads a SageMaker-style model.tar.gz, picks a threshold on
validation and writes the metrics file the ConditionStep expects, and (c) the
integration test's behavioural expectations hold for a model trained this way.
"""

import json
import tarfile

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

import evaluate
import features as F
from scripts.integration_test import FRAUD_LIKE, NORMAL
from src.pipeline.hyperparameters import DEFAULT_HYPERPARAMETERS


@pytest.fixture(scope="module")
def trained(processed_dir, tmp_path_factory):
    hp = dict(DEFAULT_HYPERPARAMETERS)
    num_round = hp.pop("num_round")
    early_stopping = hp.pop("early_stopping_rounds")

    def load(split):
        df = pd.read_csv(processed_dir / split / f"{split}.csv", header=None)
        return xgb.DMatrix(df.iloc[:, 1:].to_numpy(), label=df[0].to_numpy())

    booster = xgb.train(
        hp,
        load("train"),
        num_boost_round=num_round,
        evals=[(load("validation"), "validation")],
        early_stopping_rounds=early_stopping,
        verbose_eval=False,
    )
    work = tmp_path_factory.mktemp("evaluation")
    (work / "model").mkdir()
    model_file = work / "xgboost-model"
    booster.save_model(str(model_file))
    with tarfile.open(work / "model" / "model.tar.gz", "w:gz") as tar:
        tar.add(model_file, arcname="xgboost-model")
    for split in ("validation", "test"):
        (work / split).mkdir()
        (work / split / f"{split}.csv").write_text((processed_dir / split / f"{split}.csv").read_text())
    assert evaluate.main(["--base-dir", str(work)]) == 0
    report = json.loads((work / "evaluation" / "evaluation.json").read_text())
    return booster, report


def test_evaluation_report_shape(trained):
    _, report = trained
    metrics = report["binary_classification_metrics"]
    for name in ("pr_auc", "auc", "precision", "recall", "f1", "accuracy"):
        assert 0.0 <= metrics[name]["value"] <= 1.0
        assert metrics[name]["standard_deviation"] == "NaN"
    cm = metrics["confusion_matrix"]
    assert sum(cm["0"].values()) + sum(cm["1"].values()) == report["test_rows"]
    assert sum(cm["1"].values()) == report["test_frauds"]
    assert 0.0 < report["decision_threshold"] < 1.0


def test_model_passes_the_default_quality_gate(trained):
    _, report = trained
    metrics = report["binary_classification_metrics"]
    assert metrics["pr_auc"]["value"] >= 0.60  # pipeline default PrAucThreshold
    assert metrics["pr_auc"]["value"] > 10 * report["test_frauds"] / report["test_rows"]  # far above chance


def test_threshold_is_chosen_on_validation_not_test(trained):
    _, report = trained
    assert report["threshold_selection"] == "maximum F1 on the validation split"
    assert report["validation_frauds"] > 0


def test_best_f1_threshold_on_a_toy_example():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.7, 0.9])
    assert evaluate.best_f1_threshold(y, p) == pytest.approx(0.7)


def test_behavioural_expectations_hold(trained):
    booster, report = trained
    fraud, normal = booster.predict(xgb.DMatrix(np.array([F.prepare(FRAUD_LIKE), F.prepare(NORMAL)])))
    assert fraud >= report["decision_threshold"] > normal
