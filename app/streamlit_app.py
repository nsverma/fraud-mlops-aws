"""Card fraud detection: the demo app for the fraud-mlops-aws project.

    make app                         # http://localhost:8501
    streamlit run app/streamlit_app.py

Pages: score one transaction (with an explanation), score a CSV file, model performance with a
threshold slider, drift monitoring, and how the system works. Scores come from the built-in model
(app/model/, made by `make demo-model`), or from the live AWS API when this machine is signed in.
"""

from __future__ import annotations

import json
import os
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import demo_core as C  # noqa: E402

# Put your GitHub repository's address here to show a "Source code" link on every page.
REPO_URL = "https://github.com/nsverma/fraud-mlops-aws"

# Validated light-mode colours (diverging pair and status palette from the project's chart rules).
TOWARDS_FRAUD = "#ec4647"
TOWARDS_GENUINE = "#257de0"
CRITICAL = "#dc3c3d"
NEUTRAL = "#9c9c9c"
LINE = "#257de0"
MARKER_STORED = "#191919"
MARKER_CHOSEN = "#f47230"

PAGES = ["Score a transaction", "Score a file", "Model performance", "Drift monitoring", "How it works"]

st.set_page_config(page_title="Card fraud detection demo", page_icon=":credit_card:", layout="wide")


@st.cache_resource(show_spinner="Loading the model...")
def get_model() -> C.DemoModel:
    return C.load_model()


@st.cache_data(ttl=60, show_spinner=False)
def get_live_status(stage: str) -> dict:
    return C.live_status(stage)


@st.cache_data(show_spinner=False)
def sample_labels(_model_id: str) -> list:
    return [C.sample_label(row) for _, row in get_model().samples.iterrows()]


@st.cache_data(show_spinner=False)
def default_sample() -> int:
    """Open on the fraud the model is most sure about, so the first screen shows a catch."""
    model = get_model()
    frauds = model.samples.index[model.samples["Class"] == 1]
    if len(frauds) == 0:
        return 0
    results = C.score_builtin(model, [C.row_to_transaction(model.samples.loc[i]) for i in frauds])
    return int(frauds[int(np.argmax([r["fraud_probability"] for r in results]))])


@st.cache_data(show_spinner="Checking for drift...")
def cached_drift(_model_id: str, kind: str) -> dict:
    model = get_model()
    frame = model.traffic if kind == "normal" else C.market_shift(model.traffic)
    return C.drift_report(model, frame)


try:
    model = get_model()
except FileNotFoundError as exc:
    st.title("Card fraud detection demo")
    st.error(str(exc))
    st.code("make demo-model\nmake app", language="bash")
    st.stop()

MODEL_ID = model.metadata.get("trained_at", "")
meta = model.metadata

# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("Card fraud detection")
st.sidebar.caption("An end-to-end MLOps project on AWS")
page = st.sidebar.radio("Page", PAGES, key="page", label_visibility="collapsed")
st.sidebar.divider()

# DEMO_LIVE_MODE: "auto" (default) offers the live API when this machine can reach it; "off" hides it
# (the hosted app on AWS uses "off" unless you deploy it with LIVE_MODE=on); "on" offers it always.
LIVE_MODE = os.environ.get("DEMO_LIVE_MODE", "auto").strip().lower()
engine_choice = st.sidebar.radio(
    "Scoring engine",
    ["Built-in model"] if LIVE_MODE == "off" else ["Built-in model", "Live AWS API"],
    key="engine",
    help="The built-in model runs inside this app and always works. The live AWS API sends each "
    "transaction to the deployed Lambda and SageMaker endpoint; it needs this machine to be signed "
    "in to AWS and the serving stack to be running.",
)
engine, stage = "builtin", "prod"
if LIVE_MODE == "off":
    st.sidebar.caption("Live AWS mode is switched off for this deployment.")
if engine_choice == "Live AWS API":
    stage = st.sidebar.selectbox("Stage", C.STAGES, key="stage")
    status = get_live_status(stage)
    if status["ok"]:
        engine = "live"
        st.sidebar.success(f"Connected to `{status['function']}` in {status['region']}", icon=":material/cloud_done:")
    else:
        st.sidebar.warning(
            f"Live API not available, so the built-in model is used. {status['reason']}", icon=":material/cloud_off:"
        )

st.sidebar.divider()
m = meta["metrics"]
st.sidebar.caption(
    f"**Built-in model** · trained {meta['trained_at'][:10]} on "
    f"{meta['rows']['train']:,} transactions · test PR-AUC {m['pr_auc']:.3f} · "
    f"threshold {model.threshold:.3f}"
)
if model.is_synthetic:
    st.sidebar.warning(
        "Built from synthetic data. Run `make demo-model` with the real dataset before sharing.",
        icon=":material/science:",
    )
if REPO_URL:
    st.sidebar.markdown(f"[Source code on GitHub]({REPO_URL})")


def engine_note() -> None:
    if engine == "live":
        st.caption(f"Scores come from the **live AWS API** (`fraud-mlops-api-{stage}`).")
    else:
        st.caption(
            "Scores come from the **built-in model**."
            + ("" if LIVE_MODE == "off" else " Switch to the live AWS API in the sidebar.")
        )


# ----------------------------------------------------------------------------- page 1
def page_score() -> None:
    st.title("Is this card transaction fraud?")
    st.write(
        "Pick a real transaction from the test period, which the model never saw during training. "
        "Each one has a known answer, so you can check the model. You can also change its values."
    )
    engine_note()
    samples = model.samples
    labels = sample_labels(MODEL_ID)
    frauds = np.flatnonzero(samples["Class"].to_numpy() == 1)
    genuine = np.flatnonzero(samples["Class"].to_numpy() == 0)
    rng = np.random.default_rng()

    def pick(indices):
        st.session_state.sample_idx = int(rng.choice(indices))

    if "sample_idx" not in st.session_state:
        st.session_state.sample_idx = default_sample()
    c1, c2, c3 = st.columns([4, 1, 1], vertical_alignment="bottom")
    idx = c1.selectbox("Transaction", range(len(labels)), format_func=lambda i: labels[i], key="sample_idx")
    c2.button("Random fraud", on_click=pick, args=(frauds,), width="stretch", disabled=not len(frauds))
    c3.button("Random genuine", on_click=pick, args=(genuine,), width="stretch")

    row = samples.iloc[idx]
    original = C.row_to_transaction(row)
    with st.expander("See or change the transaction's 30 values"):
        st.caption(
            "Time is seconds from the start of the data; V1-V28 are anonymised by the bank (PCA); "
            "Amount is in euros. Edit a value and the score updates."
        )
        table = pd.DataFrame({"field": list(original), "value": [float(v) for v in original.values()]})
        edited = st.data_editor(table, disabled=["field"], hide_index=True, key=f"editor_{idx}", width="stretch")
    txn = dict(zip(edited["field"], edited["value"]))
    changed = any(abs(float(txn[k]) - float(original[k])) > 1e-9 for k in original)
    txn["transaction_id"] = row["sample_id"]

    response = None
    if engine == "live":
        if st.button("Score with the live AWS API", type="primary"):
            try:
                response = C.live_response(stage, [txn])
            except Exception as exc:  # noqa: BLE001
                st.error(f"The live API call failed: {exc}")
        if response is None:
            st.info("Press the button to send this transaction to the live API.")
    else:
        response = C.builtin_response(model, [txn])

    if response is None:
        return
    if response.get("statusCode") != 200:
        st.error(f"The API rejected the transaction: {response.get('details') or response.get('error')}")
        return

    pred = response["predictions"][0]
    p, threshold = float(pred["fraud_probability"]), float(response["decision_threshold"])
    actual = int(row["Class"])
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Fraud probability", f"{p:.1%}", border=True)
    k2.metric("Decision threshold", f"{threshold:.1%}", border=True)
    version = str(response.get("model_version"))
    k3.metric(
        "Model",
        "built-in" if version.startswith("built-in") else f"version {version}",
        border=True,
        help=f"Answered by: {version}",
    )
    k4.metric("Actual label", "edited" if changed else ("Fraud" if actual else "Genuine"), border=True)

    if pred["is_fraud"]:
        st.error("**Block and send for review.** The score is above the threshold.", icon=":material/gpp_bad:")
    else:
        st.success("**Approve.** The score is below the threshold.", icon=":material/verified_user:")
    if not changed:
        if pred["is_fraud"] and actual:
            st.caption("Correct: a real fraud, caught.")
        elif not pred["is_fraud"] and not actual:
            st.caption("Correct: a genuine transaction, approved.")
        elif actual:
            st.caption(
                "Missed: this was fraud. Some frauds look like ordinary transactions; the threshold sets how "
                "many are caught versus how many customers are bothered (see Model performance)."
            )
        else:
            st.caption("False alarm: a genuine customer would be asked to confirm this payment.")

    st.subheader("Why this score")
    if engine == "live":
        st.caption("The live API returns scores only. Switch to the built-in model to see an explanation.")
    else:
        expl = C.explain(model, txn)
        chart_data = expl.assign(
            value=expl["value"].astype(str),
            typical_genuine=expl["typical_genuine"].map(lambda v: "" if v is None or pd.isna(v) else f"{v:.4g}"),
        )
        order = list(chart_data["feature"])
        bars = (
            alt.Chart(chart_data)
            .mark_bar(cornerRadiusEnd=4, height=16)
            .encode(
                x=alt.X("contribution:Q", title="Push on the score (log-odds)"),
                y=alt.Y("feature:N", sort=order, title=None),
                color=alt.Color(
                    "direction:N",
                    scale=alt.Scale(
                        domain=["towards fraud", "towards genuine"], range=[TOWARDS_FRAUD, TOWARDS_GENUINE]
                    ),
                    legend=alt.Legend(title=None, orient="top"),
                ),
                tooltip=[
                    alt.Tooltip("feature:N", title="Feature"),
                    alt.Tooltip("value:N", title="This transaction"),
                    alt.Tooltip("typical_genuine:N", title="Typical genuine"),
                    alt.Tooltip("contribution:Q", title="Push", format="+.3f"),
                ],
            )
        )
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=NEUTRAL).encode(x="x:Q")
        st.altair_chart((bars + zero).properties(height=36 * len(chart_data) + 40), width="stretch")
        st.caption(
            "The ten features that moved this score most. Red pushes towards fraud, blue towards genuine. "
            "These are SHAP values computed by XGBoost: starting from the average score, they add up exactly "
            "to this transaction's score."
        )
        with st.expander("Values compared with a typical genuine transaction"):
            st.dataframe(
                chart_data[["feature", "value", "typical_genuine", "contribution", "direction"]],
                hide_index=True,
                width="stretch",
            )

    with st.expander("The API request and response"):
        req = {"transactions": [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in txn.items()}]}
        st.caption("This is the contract a payment system would use. The built-in model returns the same shape.")
        c_req, c_resp = st.columns(2)
        c_req.code(json.dumps(req, indent=2), language="json")
        c_resp.code(json.dumps(response, indent=2, default=str), language="json")


# ----------------------------------------------------------------------------- page 2
def page_batch() -> None:
    st.title("Score a file of transactions")
    st.write(
        "Upload a CSV with the columns `Time`, `V1`-`V28` and `Amount` (any letter case). "
        "If it also has `Class`, the page shows how many frauds were caught."
    )
    engine_note()
    limit = 1000 if engine == "live" else 50_000
    c1, c2 = st.columns([3, 2])
    uploaded = c1.file_uploader("CSV file", type="csv")
    with c2:
        n_frauds = int(model.samples["Class"].sum())
        st.download_button(
            "Download a sample file",
            model.samples.to_csv(index=False),
            "sample_transactions.csv",
            "text/csv",
            width="stretch",
            help=f"{len(model.samples)} transactions from the test period, {n_frauds} of them fraud, with labels",
        )
        if st.button("Score the sample file", width="stretch"):
            st.session_state.batch_source = "sample"
    if uploaded is not None:
        st.session_state.batch_source = "upload"
    source = st.session_state.get("batch_source")
    if source is None:
        st.info("Upload a file, or score the sample file to see how it works.")
        return
    if source == "upload" and uploaded is not None:
        df, name = pd.read_csv(uploaded), uploaded.name
    else:
        df, name = model.samples.copy(), "the sample file (test-period transactions the model never saw)"

    missing = C.missing_columns(df)
    if missing:
        st.error(f"The file is missing these columns: {', '.join(missing)}")
        return
    if len(df) > limit:
        st.warning(f"Scoring the first {limit:,} of {len(df):,} rows (the limit for this engine).")
        df = df.head(limit)

    with st.spinner(f"Scoring {len(df):,} transactions..."):
        try:
            scored = C.score_frame(model, df, engine, stage)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Scoring failed: {exc}")
            return

    flagged = int((scored["decision"] == "FRAUD").sum())
    invalid = int((scored["decision"] == "invalid").sum())
    label = C.label_column(scored)
    cols = st.columns(4)
    cols[0].metric("Transactions", f"{len(scored):,}", border=True)
    cols[1].metric("Flagged as fraud", f"{flagged:,}", border=True)
    cols[2].metric("Invalid rows", f"{invalid:,}", border=True)
    if label:
        actual = pd.to_numeric(scored[label], errors="coerce").fillna(0).astype(int)
        caught = int(((scored["decision"] == "FRAUD") & (actual == 1)).sum())
        cols[3].metric(
            "Frauds caught", f"{caught} of {int(actual.sum())}", border=True, help="Uses the file's Class column"
        )
    st.caption(f"Scored {name}. Highest scores first.")

    show = scored.sort_values("fraud_probability", ascending=False, na_position="last")
    first = [c for c in ("transaction_id", "sample_id") if c in show.columns]
    lead = first + ["fraud_probability", "decision"] + ([label] if label else []) + ["Amount", "Time"]
    show = show.assign(error=show["error"].fillna(""), hour=show["Time"].map(C.hour_of_day))
    lead = [c if c != "Time" else "hour" for c in lead]
    view = show[lead + ["error"]].head(500)
    st.dataframe(
        view,
        hide_index=True,
        width="stretch",
        column_config={
            "fraud_probability": st.column_config.ProgressColumn(
                "Fraud probability", min_value=0.0, max_value=1.0, format="percent"
            ),
            "Amount": st.column_config.NumberColumn("Amount (€)", format="%.2f"),
            "hour": st.column_config.TextColumn("Time of day"),
        },
    )
    if len(show) > 500:
        st.caption("Showing the 500 highest scores; the download has every row.")
    st.download_button(
        "Download the results (CSV)", scored.to_csv(index=False), "scored_transactions.csv", "text/csv", type="primary"
    )


# ----------------------------------------------------------------------------- page 3
def page_model() -> None:
    st.title("How good is the model?")
    rate = meta["fraud_rate"]
    st.write(
        f"Measured on the test period: the newest {meta['rows']['test']:,} transactions, which the model never "
        f"saw while training, with {meta['frauds']['test']} frauds. Only {rate:.2%} of transactions are fraud, "
        f"so accuracy is meaningless (approving everything is {1 - rate:.1%} accurate). PR-AUC is the measure."
    )
    k = st.columns(4)
    k[0].metric(
        "PR-AUC",
        f"{m['pr_auc']:.3f}",
        border=True,
        help=f"Area under the precision-recall curve. A random model scores about {rate:.4f}.",
    )
    k[1].metric("ROC-AUC", f"{m['auc']:.3f}", border=True)
    k[2].metric(
        "Precision",
        f"{m['precision']:.1%}",
        border=True,
        help="Of the flagged transactions, how many were fraud (at the stored threshold)",
    )
    k[3].metric(
        "Recall",
        f"{m['recall']:.1%}",
        border=True,
        help="Of the frauds, how many were flagged (at the stored threshold)",
    )

    st.subheader("Choose the threshold")
    st.write(
        "A lower threshold catches more fraud but blocks more genuine customers. The stored threshold "
        f"({model.threshold:.3f}) gives the best balance (F1) on the validation period."
    )
    default = float(min(0.99, max(0.01, round(model.threshold, 2))))
    thr = st.slider("Decision threshold", 0.01, 0.99, default, 0.01, key="threshold")
    t = C.threshold_metrics(model.test_y, model.test_p, thr)
    total_fraud = t["tp"] + t["fn"]
    c = st.columns(4)
    c[0].metric("Frauds caught", f"{t['tp']} of {total_fraud}", border=True)
    c[1].metric("Frauds missed", f"{t['fn']}", border=True)
    c[2].metric("Genuine customers blocked", f"{t['fp']:,}", border=True)
    c[3].metric("Precision / recall", f"{t['precision']:.0%} / {t['recall']:.0%}", border=True)

    left, right = st.columns([2, 3])
    with left:
        st.markdown("**Confusion matrix** (test period)")
        cm = pd.DataFrame(
            {"Flagged as fraud": [t["tp"], t["fp"]], "Approved": [t["fn"], t["tn"]]},
            index=["Actual fraud", "Actual genuine"],
        )
        st.dataframe(cm, width="stretch")
        st.caption(f"{t['flagged']:,} of {len(model.test_y):,} transactions would be sent for review.")
    with right:
        curve = pd.DataFrame(meta["pr_curve"])
        stored = C.threshold_metrics(model.test_y, model.test_p, model.threshold)
        points = pd.DataFrame(
            [
                {
                    "recall": stored["recall"],
                    "precision": stored["precision"],
                    "point": "stored threshold",
                    "threshold": model.threshold,
                },
                {"recall": t["recall"], "precision": t["precision"], "point": "your threshold", "threshold": thr},
            ]
        )
        line = (
            alt.Chart(curve)
            .mark_line(color=LINE, strokeWidth=2)
            .encode(
                x=alt.X("recall:Q", title="Recall (share of frauds caught)", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y(
                    "precision:Q", title="Precision (share of flags that are fraud)", scale=alt.Scale(domain=[0, 1])
                ),
                tooltip=[
                    alt.Tooltip("threshold:Q", format=".3f"),
                    alt.Tooltip("recall:Q", format=".2f"),
                    alt.Tooltip("precision:Q", format=".2f"),
                ],
            )
        )
        stored_dot = (
            alt.Chart(points.iloc[[0]])
            .mark_point(filled=True, size=90, shape="circle", color=MARKER_STORED)
            .encode(
                x="recall:Q",
                y="precision:Q",
                tooltip=[
                    "point:N",
                    alt.Tooltip("threshold:Q", format=".3f"),
                    alt.Tooltip("recall:Q", format=".2f"),
                    alt.Tooltip("precision:Q", format=".2f"),
                ],
            )
        )
        chosen_dot = (
            alt.Chart(points.iloc[[1]])
            .mark_point(filled=False, size=260, strokeWidth=3, shape="circle", color=MARKER_CHOSEN)
            .encode(
                x="recall:Q",
                y="precision:Q",
                tooltip=[
                    "point:N",
                    alt.Tooltip("threshold:Q", format=".3f"),
                    alt.Tooltip("recall:Q", format=".2f"),
                    alt.Tooltip("precision:Q", format=".2f"),
                ],
            )
        )
        dots = stored_dot + chosen_dot
        st.markdown("**Precision-recall curve** (test period)")
        st.altair_chart((line + dots).properties(height=320), width="stretch")
        st.caption("Black dot: the stored threshold. Orange ring: the threshold you chose.")

    with st.expander("How this model was built"):
        src = meta["data_source"]
        st.markdown(
            f"- **Data:** {src.get('name', src['type'])}, {meta['rows']['input']:,} rows; "
            f"{meta['rows']['after_cleaning']:,} after removing duplicates and invalid rows\n"
            f"- **Split by time:** train {meta['rows']['train']:,} ({meta['frauds']['train']} frauds), "
            f"validation {meta['rows']['validation']:,} ({meta['frauds']['validation']}), "
            f"test {meta['rows']['test']:,} ({meta['frauds']['test']})\n"
            f"- **Model:** XGBoost {meta['xgboost_version']}, {meta['n_trees']} trees (early stopping on "
            f"validation PR-AUC)\n"
            f"- **Threshold:** {model.threshold:.4f}, {meta['threshold_selection']}\n"
            f"- **Recipe:** {meta['recipe']}"
        )
        st.json(meta["hyperparameters"], expanded=False)


# ----------------------------------------------------------------------------- page 4
def page_drift() -> None:
    st.title("Does live traffic still look like the training data?")
    st.write(
        "Models go wrong quietly when the world changes. The drift monitor compares each of the 31 features "
        "of recent traffic with the training data using the Population Stability Index (PSI). A feature has "
        "drifted when its PSI is above 0.2; when 20% of features drift, the alarm fires and, in AWS, starts "
        "the training pipeline automatically."
    )
    options = ["Normal traffic", "After a market change", "Upload a CSV"]
    if engine == "live":
        options.append("Latest report from AWS")
    choice = st.radio("Traffic to check", options, horizontal=True, key="drift_source")
    report = None
    if choice == "Normal traffic":
        st.caption("1,000 real transactions taken across the whole dataset.")
        report = cached_drift(MODEL_ID, "normal")
    elif choice == "After a market change":
        st.caption(
            "The same 1,000 transactions after the change used in the AWS demo: amounts 2-3 times larger, "
            "half the activity at night, and different behaviour on V1-V7."
        )
        report = cached_drift(MODEL_ID, "shifted")
    elif choice == "Upload a CSV":
        uploaded = st.file_uploader(
            "CSV with Time, V1-V28 and Amount (at least 200 rows)", type="csv", key="drift_upload"
        )
        if uploaded is None:
            return
        df = pd.read_csv(uploaded)
        missing = C.missing_columns(df)
        if missing:
            st.error(f"The file is missing these columns: {', '.join(missing)}")
            return
        report = C.drift_report(model, df)
    else:
        try:
            report = C.live_drift_report("prod")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read the latest drift report: {exc}")
            return
        st.caption(
            f"From `{report['source']}`, checked {report.get('checked_at', '?')}. "
            f"Alarm state in CloudWatch: **{report['alarm_state']}**."
        )
        if report.get("status") != "ok" or "features" not in report:
            st.info(f"The monitor's last run reported `{report.get('status')}`: {report.get('detail', '')}")
            return

    n_features = len(report["features"])
    if report["alarm"]:
        st.error(
            f"**Drift alarm.** {report['drifted_features']} of {n_features} features drifted "
            f"({report['drifted_share']:.0%}, alarm at {C.ALARM_SHARE:.0%}). In AWS this starts the training "
            "pipeline, which retrains on the newest data version.",
            icon=":material/warning:",
        )
    else:
        st.success(
            f"**No drift alarm.** {report['drifted_features']} of {n_features} features drifted "
            f"({report['drifted_share']:.0%}, alarm at {C.ALARM_SHARE:.0%}).",
            icon=":material/check_circle:",
        )
    k = st.columns(3)
    k[0].metric("Transactions checked", f"{report['n_rows']:,}", border=True)
    k[1].metric("Drifted features", f"{report['drifted_features']} of {n_features}", border=True)
    k[2].metric("Highest PSI", f"{report['max_psi']:.3f}", border=True)

    table = C.drift_table(report)
    table["status"] = np.where(table["drifted"], "drifted", "stable")
    order = list(table["feature"])
    bars = (
        alt.Chart(table)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "feature:N", sort=order, title=None, axis=alt.Axis(labelAngle=-60, labelOverlap=False, labelFontSize=10)
            ),
            y=alt.Y("psi:Q", title="PSI"),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=["drifted", "stable"], range=[CRITICAL, NEUTRAL]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("feature:N"),
                alt.Tooltip("psi:Q", format=".3f"),
                alt.Tooltip("status:N"),
                alt.Tooltip("baseline_mean:Q", title="Training mean", format=".3f"),
                alt.Tooltip("current_mean:Q", title="Current mean", format=".3f"),
            ],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"y": [report.get("psi_threshold", 0.2)]}))
        .mark_rule(color="#191919", strokeDash=[4, 4])
        .encode(y="y:Q")
    )
    st.altair_chart((bars + rule).properties(height=320), width="stretch")
    st.caption(
        "Features sorted by PSI. The dashed line is the drift line (PSI 0.2): a bar above it is a drifted "
        "feature. Hover over a bar to compare its training and current averages."
    )
    with st.expander("All features"):
        st.dataframe(table, hide_index=True, width="stretch")


# ----------------------------------------------------------------------------- page 5
def page_about() -> None:
    st.title("How the system works")
    st.write(
        "This app is the front end of an end-to-end MLOps project on AWS. Behind it, a SageMaker pipeline "
        "checks each new version of the data, trains XGBoost, and registers the model only if its PR-AUC passes "
        "a quality gate. A person approves it; GitHub Actions deploys it to a staging endpoint, runs integration "
        "tests, and after a second approval rolls it out to production with automatic rollback. A Lambda API "
        "scores transactions and logs them; an hourly monitor compares that traffic with the training data and, "
        "when it drifts, starts retraining by itself."
    )
    diagram = os.path.join(ROOT, "docs", "architecture.png")
    if os.path.exists(diagram):
        st.image(diagram, width="stretch")
    st.subheader("What you can try in this app")
    st.markdown(
        "| Page | What it shows | In the AWS system |\n"
        "| --- | --- | --- |\n"
        "| Score a transaction | A fraud score, the decision, and why | The Lambda API and SageMaker endpoint |\n"
        "| Score a file | Batch scoring with downloadable results | The same API, 100 transactions per call |\n"
        "| Model performance | PR-AUC, confusion matrix, threshold trade-off | Evaluation step and quality gate |\n"
        "| Drift monitoring | PSI per feature and the drift alarm | The hourly drift monitor and CloudWatch alarm |"
    )
    st.subheader("About the data")
    st.write(
        "284,807 card transactions made by European cardholders over two days in September 2013, of which 492 "
        "are fraud. Collected by Worldline and the Machine Learning Group of Université Libre de Bruxelles, and "
        "published on Kaggle under the Database Contents License (DbCL) v1.0. V1-V28 are the result of a PCA "
        "transformation, so the original card details stay private."
    )
    if REPO_URL:
        st.markdown(f"**Source code:** [{REPO_URL}]({REPO_URL})")


{
    "Score a transaction": page_score,
    "Score a file": page_batch,
    "Model performance": page_model,
    "Drift monitoring": page_drift,
    "How it works": page_about,
}[page]()
