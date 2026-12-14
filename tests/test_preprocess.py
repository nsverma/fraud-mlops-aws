"""Data tests ("Junit4Data") and preprocessing tests for src/ml/preprocess.py."""

import json

import numpy as np
import pandas as pd
import pytest

import features as F
import preprocess


def run_on(tmp_path, df, *extra):
    (tmp_path / "input").mkdir()
    df.to_csv(tmp_path / "input" / "transactions.csv", index=False)
    code = preprocess.main(["--base-dir", str(tmp_path), *extra])
    report = json.loads((tmp_path / "reports" / "validation_report.json").read_text())
    return code, report


def failed_checks(report):
    return {c["check"] for c in report["checks"] if not c["passed"]}


def test_outputs_have_the_xgboost_layout(processed_dir):
    for split in ("train", "validation", "test"):
        df = pd.read_csv(processed_dir / split / f"{split}.csv", header=None)
        assert df.shape[1] == 1 + len(F.FEATURE_NAMES)  # label first, then 31 features
        assert set(df[0].unique()) <= {0, 1}
        assert not df.isna().any().any()


def test_split_is_by_time_with_frauds_in_every_split(processed_dir):
    manifest = json.loads((processed_dir / "reports" / "data_manifest.json").read_text())
    assert manifest["split_method"] == "time"
    rows, frauds = manifest["rows"], manifest["frauds"]
    total = sum(rows.values())
    assert abs(rows["train"] / total - 0.70) < 0.01
    assert min(frauds.values()) >= preprocess.MIN_FRAUDS_PER_SPLIT
    assert len(manifest["input_sha256"]) == 64


def test_rows_are_in_time_order_across_splits(raw_df):
    X, y, times, _, _ = preprocess.clean_and_encode(raw_df)
    assert np.all(np.diff(times) >= 0)
    (_, _), (_, _), (X_te, _) = preprocess.split(X, y, 0.7, 0.15, "time", 42)
    assert len(X_te) == len(X) - int(len(X) * 0.85)


def test_duplicates_and_missing_amounts_are_cleaned(raw_df):
    assert raw_df.duplicated().sum() > 0 and raw_df["Amount"].isna().sum() > 0
    X, y, _, examples, n_invalid = preprocess.clean_and_encode(raw_df)
    assert n_invalid == raw_df.drop_duplicates()["Amount"].isna().sum()
    assert "Amount" in examples[0]["errors"][0]
    assert len(y) == len(raw_df.drop_duplicates()) - n_invalid
    assert not np.isnan(X).any()


def test_baseline_profile_written(processed_dir):
    profile = json.loads((processed_dir / "baseline" / "baseline_profile.json").read_text())
    manifest = json.loads((processed_dir / "reports" / "data_manifest.json").read_text())
    assert profile["feature_names"] == F.FEATURE_NAMES
    assert profile["n_rows"] == sum(manifest["rows"].values())  # all cleaned rows, not just the training slice
    assert 0.0 < profile["positive_rate"] < 0.05


def test_training_and_serving_encode_identically(raw_df):
    """Guard against training/serving skew: the batch path and the API path must agree."""
    df = raw_df.dropna().drop_duplicates().sort_values("Time", kind="stable").head(500)
    X_batch, _, _, _, _ = preprocess.clean_and_encode(df)
    # What the API receives: JSON, possibly with lower-case keys.
    records = json.loads(df[F.RAW_FEATURE_COLUMNS].rename(columns=str.lower).to_json(orient="records"))
    X_api = np.array([F.prepare(r) for r in records])
    np.testing.assert_allclose(X_batch, X_api, rtol=0, atol=1e-6)


def test_random_split_option(tmp_path, raw_df):
    code, _ = run_on(tmp_path, raw_df, "--split", "random")
    assert code == 0
    manifest = json.loads((tmp_path / "reports" / "data_manifest.json").read_text())
    assert manifest["split_method"] == "random"


def test_missing_column_fails_the_pipeline(tmp_path, raw_df):
    code, report = run_on(tmp_path, raw_df.drop(columns=["V14"]))
    assert code == 1
    assert failed_checks(report) == {"required_columns_present"}


def test_label_corruption_fails(tmp_path, raw_df):
    df = raw_df.copy()
    df.loc[df.index[:50], "Class"] = 2
    code, report = run_on(tmp_path, df)
    assert code == 1 and "label_is_binary" in failed_checks(report)


def test_fraud_rate_out_of_range_fails(tmp_path, raw_df):
    df = raw_df.copy()
    df["Class"] = 0
    code, report = run_on(tmp_path, df)
    assert code == 1 and "fraud_rate_in_range" in failed_checks(report)


def test_too_many_invalid_rows_fails(tmp_path, raw_df):
    df = raw_df.copy()
    df.loc[df.sample(frac=0.03, random_state=0).index, "Amount"] = -1
    code, report = run_on(tmp_path, df)
    assert code == 1 and "invalid_row_rate" in failed_checks(report)
    assert report["invalid_examples"]


def test_duplicate_flood_fails(tmp_path, raw_df):
    df = pd.concat([raw_df, raw_df.sample(frac=0.05, random_state=1)])
    code, report = run_on(tmp_path, df)
    assert code == 1 and "duplicate_row_rate" in failed_checks(report)


def test_too_few_rows_fails(tmp_path, raw_df):
    code, report = run_on(tmp_path, raw_df.head(500))
    assert code == 1 and "minimum_row_count" in failed_checks(report)


@pytest.mark.parametrize("col", ["V14", "Amount"])
def test_high_missing_rate_fails(tmp_path, raw_df, col):
    df = raw_df.copy()
    df.loc[df.sample(frac=0.05, random_state=1).index, col] = np.nan
    code, report = run_on(tmp_path, df)
    assert code == 1 and "missing_rate" in failed_checks(report)


def test_too_few_frauds_in_a_split_fails(tmp_path, raw_df):
    df = raw_df.copy()
    late = df["Time"] > df["Time"].quantile(0.80)
    df.loc[late, "Class"] = 0  # no fraud at all in the test period
    code, report = run_on(tmp_path, df)
    assert code == 1 and "frauds_per_split" in failed_checks(report)
