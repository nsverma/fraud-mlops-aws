"""Tests for step 1, data exploration: the numbers are right and the report says what they mean."""

from __future__ import annotations

import os

import pandas as pd
import pytest

from scripts import explore_data as E


@pytest.fixture(scope="module")
def report(raw_df):
    return E.explore(raw_df)


def test_counts_match_the_data(raw_df, report):
    labels = pd.to_numeric(raw_df["Class"], errors="coerce")
    assert report["rows_raw"] == len(raw_df)
    assert report["duplicate_rows"] == int(raw_df.duplicated().sum())
    assert report["missing_values"] == int(raw_df.isna().sum().sum())
    assert report["frauds"] <= int((labels == 1).sum())
    assert 0.003 < report["fraud_rate"] < 0.007  # the fixture uses 0.5%


def test_hours_and_time_split_cover_every_clean_row(report):
    hourly = report["hourly"]
    assert list(hourly["hour"]) == list(range(24))
    assert hourly["transactions"].sum() == report["rows_clean"]
    assert hourly["frauds"].sum() == report["frauds"]
    assert all(0 <= v <= 1 for v in report["period_fraud_rates"].values())
    assert 47 < report["time_span_hours"] <= 48


def test_strongest_features_come_first(report):
    aucs = [s["single_feature_auc"] for s in report["separation"]]
    assert aucs == sorted(aucs, reverse=True)
    assert all(0.5 <= a <= 1 for a in aucs)
    # The synthetic generator shifts frauds most on these, as in the real data.
    assert {s["feature"] for s in report["separation"][:4]} <= {"V14", "V17", "V12", "V10", "V16", "V3"}
    assert report["max_pca_correlation"]["value"] < 0.2


def test_report_has_every_section_and_the_decisions(report, tmp_path):
    path = E.write(report, str(tmp_path), "test data")
    text = open(path).read()
    for heading in [
        "## 1. Shape and schema",
        "## 2. Quality",
        "## 3. Class balance",
        "## 4. Time",
        "## 5. Amount",
        "## 6. Which features separate fraud on their own",
        "## 7. Correlation",
        "## What this means for the next steps",
    ]:
        assert heading in text
    for decision in ["PR-AUC", "Split by time", "hour of day", "baseline"]:
        assert decision in text
    assert os.path.exists(tmp_path / "feature_separation.csv")
    assert len(pd.read_csv(tmp_path / "hourly.csv")) == 24


def test_missing_columns_are_named(raw_df):
    with pytest.raises(ValueError, match="V14"):
        E.explore(raw_df.drop(columns=["V14"]))


def test_command_line_with_synthetic_data(tmp_path, capsys):
    assert E.main(["--generate", "--rows", "20000", "--out", str(tmp_path)]) == 0
    assert "strongest single features" in capsys.readouterr().out
    assert os.path.exists(tmp_path / "summary.md")
