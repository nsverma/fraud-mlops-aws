"""Tests for the demo app: the model builder, the app's logic, and every page rendering without errors."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from app import build_model
from app import demo_core as C

APP_FILE = os.path.join(os.path.dirname(__file__), "..", "app", "streamlit_app.py")


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory, raw_df):
    out = tmp_path_factory.mktemp("demo_model")
    build_model.build(raw_df, str(out), {"type": "synthetic", "rows": len(raw_df)})
    return str(out)


@pytest.fixture(scope="module")
def model(model_dir):
    return C.load_model(model_dir)


def test_builder_writes_everything_the_app_needs(model_dir, model):
    names = {
        "model.json",
        "metadata.json",
        "baseline_profile.json",
        "samples.csv",
        "traffic.csv",
        "test_predictions.csv",
    }
    assert names <= set(os.listdir(model_dir))
    meta = model.metadata
    assert 0.0 < meta["decision_threshold"] < 1.0
    assert meta["threshold_selection"] == "maximum F1 on the validation split"
    assert meta["metrics"]["pr_auc"] > 0.3
    assert meta["n_trees"] == meta["best_iteration"] + 1
    assert set(model.samples["Class"]) == {0, 1}
    assert len(model.traffic) == build_model.TRAFFIC_ROWS
    total = sum(os.path.getsize(os.path.join(model_dir, n)) for n in names)
    assert total < 10 * 1024 * 1024, "the model folder must stay small enough to commit"


def test_samples_come_from_the_test_period(model, raw_df):
    times = np.sort(raw_df.drop_duplicates()["Time"].dropna().to_numpy())
    first_test_time = times[int(len(times) * (build_model.TRAIN_RATIO + build_model.VAL_RATIO)) - 5]
    assert model.samples["Time"].min() >= first_test_time


def test_pr_curve_keeps_every_recall_step(model):
    curve = pd.DataFrame(model.metadata["pr_curve"])
    assert curve["recall"].nunique() >= int(model.test_y.sum())  # one point per fraud found, at least


def test_stored_metrics_match_the_saved_predictions(model):
    t = C.threshold_metrics(model.test_y, model.test_p, model.threshold)
    cm = model.metadata["confusion_matrix"]
    assert (t["tp"], t["fn"], t["fp"], t["tn"]) == (cm["1"]["1"], cm["1"]["0"], cm["0"]["1"], cm["0"]["0"])


def test_frauds_score_higher_than_genuine(model):
    rows = [C.row_to_transaction(r) for _, r in model.samples.iterrows()]
    probs = np.array([r["fraud_probability"] for r in C.score_builtin(model, rows)])
    labels = model.samples["Class"].to_numpy()
    assert probs[labels == 1].mean() > 10 * probs[labels == 0].mean()


def test_builtin_response_matches_the_api_contract(model):
    txn = C.row_to_transaction(model.samples.iloc[0])
    ok = C.builtin_response(model, [dict(txn, transaction_id="T1")])
    assert ok["statusCode"] == 200
    assert set(ok["predictions"][0]) == {"index", "transaction_id", "fraud_probability", "is_fraud"}
    bad = dict(txn)
    del bad["V14"]
    rejected = C.builtin_response(model, [bad])
    assert rejected["statusCode"] == 400
    assert rejected["details"] == [{"index": 0, "error": "missing or not a number: V14"}]


def test_explanation_adds_up_to_the_score(model):
    txn = C.row_to_transaction(model.samples.iloc[0])
    expl = C.explain(model, txn)
    prob = C.score_builtin(model, [txn])[0]["fraud_probability"]
    assert C.sigmoid(expl.attrs["log_odds"]) == pytest.approx(prob, abs=1e-5)
    assert len(expl) == 10
    full = C.explain(model, txn, top=100)
    assert "Hour of day" in set(full["feature"]) and "hour_sin" not in set(full["feature"])
    assert len(full) == len(model.metadata["feature_names"]) - 1  # hour_sin + hour_cos shown as one


def test_score_frame_accepts_any_case_and_flags_bad_rows(model):
    df = model.samples.head(20).rename(columns=str.lower).copy()
    df.loc[3, "amount"] = np.nan
    scored = C.score_frame(model, df)
    assert scored.loc[3, "decision"] == "invalid" and "Amount" in scored.loc[3, "error"]
    assert scored.drop(index=3)["fraud_probability"].notna().all()
    assert C.missing_columns(df.drop(columns=["v14"])) == ["V14"]
    assert C.label_column(df) == "class"


def test_drift_normal_traffic_is_quiet_and_market_change_alarms(model):
    normal = C.drift_report(model, model.traffic)
    shifted = C.drift_report(model, C.market_shift(model.traffic))
    assert not normal["alarm"] and normal["drifted_features"] == 0
    assert shifted["alarm"] and shifted["drifted_share"] >= C.ALARM_SHARE
    table = C.drift_table(shifted)
    assert table["psi"].is_monotonic_decreasing and len(table) == len(model.metadata["feature_names"])


def test_live_scoring_batches_requests_and_maps_answers(model, monkeypatch):
    calls = []

    def fake_response(stage, transactions):
        calls.append(len(transactions))
        preds = [
            {"index": i, "transaction_id": t.get("transaction_id"), "fraud_probability": 0.9, "is_fraud": True}
            for i, t in enumerate(transactions)
        ]
        return {"statusCode": 200, "predictions": preds, "decision_threshold": 0.5, "model_version": 3}

    monkeypatch.setattr(C, "live_response", fake_response)
    rows = [C.row_to_transaction(r) for _, r in model.traffic.head(250).iterrows()]
    rows[7] = {k: v for k, v in rows[7].items() if k != "V3"}
    results = C.live_score("prod", rows)
    assert calls == [100, 100, 49]
    assert results[7]["error"] and results[7]["fraud_probability"] is None
    assert all(r["is_fraud"] for i, r in enumerate(results) if i != 7)


def test_live_status_reports_instead_of_raising(monkeypatch):
    import boto3

    monkeypatch.setattr(boto3.session.Session, "get_credentials", lambda self: None)
    status = C.live_status("prod")
    assert status["ok"] is False and "aws login" in status["reason"]


# ---------------------------------------------------------------------------- the pages


@pytest.fixture()
def app(model_dir, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DEMO_MODEL_DIR", model_dir)
    st.cache_resource.clear()
    st.cache_data.clear()
    at = AppTest.from_file(APP_FILE, default_timeout=120)
    at.run()
    return at


def _go(at, page):
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_every_page_renders(app):
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert labels[:2] == ["Fraud probability", "Decision threshold"]
    for page in ["Score a file", "Model performance", "Drift monitoring", "How it works", "Score a transaction"]:
        _go(app, page)


def test_score_page_opens_on_a_caught_fraud(app):
    assert app.error and "Block" in app.error[0].value
    assert [m.value for m in app.metric if m.label == "Actual label"] == ["Fraud"]


def test_batch_page_scores_the_sample_file(app):
    _go(app, "Score a file")
    app.button[0].click().run()
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Transactions"] == str(len(C.load_model().samples))
    assert "Frauds caught" in metrics


def test_threshold_slider_changes_the_trade_off(app):
    _go(app, "Model performance")
    before = {m.label: m.value for m in app.metric}
    app.slider(key="threshold").set_value(0.01).run()
    after = {m.label: m.value for m in app.metric}
    assert int(after["Genuine customers blocked"].replace(",", "")) >= int(before["Genuine customers blocked"])


def test_drift_page_shows_the_alarm_after_a_market_change(app):
    _go(app, "Drift monitoring")
    assert app.success and "No drift alarm" in app.success[0].value
    app.radio(key="drift_source").set_value("After a market change").run()
    assert app.error and "Drift alarm" in app.error[0].value


def test_missing_model_explains_how_to_build_it(tmp_path, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DEMO_MODEL_DIR", str(tmp_path))
    st.cache_resource.clear()
    at = AppTest.from_file(APP_FILE, default_timeout=60)
    at.run()
    assert at.error and "make demo-model" in at.error[0].value
    json.dumps([e.value for e in at.error])  # plain text, no exceptions


def test_live_mode_uses_the_api_answer(app, model, monkeypatch):
    def fake_response(stage, transactions):
        preds = [
            {
                "index": 0,
                "transaction_id": transactions[0]["transaction_id"],
                "fraud_probability": 0.97,
                "is_fraud": True,
            }
        ]
        return {
            "statusCode": 200,
            "model_version": 2,
            "decision_threshold": 0.31,
            "predictions": preds,
            "latency_ms": 41,
        }

    monkeypatch.setattr(
        C, "live_status", lambda stage: {"ok": True, "function": f"fraud-mlops-api-{stage}", "region": "us-east-1"}
    )
    monkeypatch.setattr(C, "live_response", fake_response)
    app.sidebar.radio(key="engine").set_value("Live AWS API").run()
    assert app.sidebar.success and "fraud-mlops-api-prod" in app.sidebar.success[0].value
    live_button = [b for b in app.button if b.label == "Score with the live AWS API"][0]
    live_button.click().run()
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Model"] == "version 2" and metrics["Fraud probability"] == "97.0%"
    assert not app.exception


def test_live_drift_report_is_shown(app, model, monkeypatch):
    report = C.drift_report(model, C.market_shift(model.traffic))
    report.update(
        status="ok",
        alarm_state="ALARM",
        source="s3://bucket/monitoring/prod/reports/latest.json",
        checked_at="2026-12-14T10:00:00+00:00",
    )
    monkeypatch.setattr(C, "live_status", lambda stage: {"ok": True, "function": "f", "region": "us-east-1"})
    monkeypatch.setattr(C, "live_drift_report", lambda stage="prod": report)
    app.sidebar.radio(key="engine").set_value("Live AWS API").run()
    _go(app, "Drift monitoring")
    app.radio(key="drift_source").set_value("Latest report from AWS").run()
    assert app.error and "Drift alarm" in app.error[0].value
    assert any("ALARM" in c.value for c in app.caption)


def test_live_mode_can_be_switched_off_for_a_hosted_app(model_dir, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DEMO_MODEL_DIR", model_dir)
    monkeypatch.setenv("DEMO_LIVE_MODE", "off")
    st.cache_resource.clear()
    st.cache_data.clear()
    at = AppTest.from_file(APP_FILE, default_timeout=120)
    at.run()
    assert at.sidebar.radio(key="engine").options == ["Built-in model"]
    assert any("switched off" in c.value for c in at.sidebar.caption)
    assert not [c for c in at.main.caption if "live AWS API" in c.value]
    assert not at.exception
