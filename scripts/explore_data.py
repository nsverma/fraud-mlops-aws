"""Step 1 of the project: explore the raw data before deciding anything.

    make explore                                         # data/creditcard.csv if present, else synthetic
    python -m scripts.explore_data --file data/creditcard.csv
    python -m scripts.explore_data --generate            # synthetic stand-in, no download

Answers the questions every later step depends on, and writes the answers to
reports/eda/summary.md (plus two CSV tables) so they can be committed and read on GitHub:

    1. Shape and schema       Are the 31 expected columns there, and numeric?
    2. Quality                Missing values, exact duplicates, out-of-range values
    3. Class balance          How rare is fraud?            -> PR-AUC, scale_pos_weight
    4. Time                   What does Time mean?          -> hour of day; split by time
    5. Amount                 How do amounts differ?        -> keep raw (trees need no scaling)
    6. Separation             Which features tell fraud apart on their own?
    7. Correlation            Are the features redundant?

Only aggregates are written, never a raw row, so the report is safe to publish.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.generate_data import generate

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "ml"))
import features as F  # noqa: E402

DEFAULT_FILE = "data/creditcard.csv"
DEFAULT_OUT = "reports/eda"
TIME_SPLIT = (0.70, 0.15)  # the pipeline's train / validation shares


def _numeric(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    return df[columns].apply(pd.to_numeric, errors="coerce")


def explore(df: pd.DataFrame) -> Dict[str, Any]:
    """All the exploration numbers, as plain Python values."""
    expected = F.RAW_FEATURE_COLUMNS + [F.LABEL_COLUMN]
    missing_columns = [c for c in expected if c not in df.columns]
    if missing_columns:
        raise ValueError(f"missing columns: {', '.join(missing_columns)}")
    extra_columns = [c for c in df.columns if c not in expected]

    raw = _numeric(df, expected)
    non_numeric = int((raw.isna() & df[expected].notna()).sum().sum())
    missing_by_column = df[expected].isna().sum()
    duplicates = df[expected].duplicated()

    labels = raw[F.LABEL_COLUMN]
    valid_label = labels.isin([0, 1])
    data = raw[valid_label & raw.notna().all(axis=1)].copy()
    y = data[F.LABEL_COLUMN].astype(int)
    frauds, rows = int(y.sum()), len(data)

    out_of_range = 0
    for col, (low, high) in F.RANGES.items():
        out_of_range += int(((data[col] < low) | (data[col] > high)).sum())

    # Time: seconds since the first transaction of the extract.
    hours = (data["Time"] % F.SECONDS_PER_DAY) // 3600
    hourly = (
        pd.DataFrame({"hour": hours.astype(int), "fraud": y})
        .groupby("hour")["fraud"]
        .agg(transactions="size", frauds="sum")
        .reindex(range(24), fill_value=0)
    )
    hourly["fraud_rate"] = hourly["frauds"] / hourly["transactions"].replace(0, np.nan)
    ordered = data.sort_values("Time", kind="stable")[F.LABEL_COLUMN].to_numpy()
    a, b = int(len(ordered) * TIME_SPLIT[0]), int(len(ordered) * sum(TIME_SPLIT))
    period_rates = {
        "train (first 70%)": float(ordered[:a].mean()),
        "validation (next 15%)": float(ordered[a:b].mean()),
        "test (last 15%)": float(ordered[b:].mean()),
    }

    # Amount by class.
    amount = {}
    for name, part in (("genuine", data[y == 0]["Amount"]), ("fraud", data[y == 1]["Amount"])):
        amount[name] = {
            "median": float(part.median()),
            "mean": float(part.mean()),
            "p95": float(part.quantile(0.95)),
            "max": float(part.max()),
            "zero_share": float((part == 0).mean()),
        }

    # How well does each feature separate fraud from genuine on its own?
    separation = []
    if 0 < frauds < rows:
        for col in F.PCA_COLUMNS + ["Amount", "Time"]:
            auc = roc_auc_score(y, data[col])
            separation.append(
                {
                    "feature": col,
                    "single_feature_auc": round(float(max(auc, 1 - auc)), 4),
                    "fraud_is": "lower" if auc < 0.5 else "higher",
                    "genuine_median": round(float(data.loc[y == 0, col].median()), 4),
                    "fraud_median": round(float(data.loc[y == 1, col].median()), 4),
                }
            )
        separation.sort(key=lambda r: r["single_feature_auc"], reverse=True)

    corr = data[F.PCA_COLUMNS].corr().abs().to_numpy(copy=True)
    np.fill_diagonal(corr, 0.0)
    i, j = np.unravel_index(np.argmax(corr), corr.shape)
    amount_corr = data[F.PCA_COLUMNS].corrwith(data["Amount"]).abs().sort_values(ascending=False)

    return {
        "rows_raw": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_columns": missing_columns,
        "extra_columns": extra_columns,
        "missing_values": int(missing_by_column.sum()),
        "worst_missing_column": str(missing_by_column.idxmax()) if missing_by_column.sum() else None,
        "non_numeric_values": non_numeric,
        "invalid_labels": int((~valid_label & labels.notna()).sum()),
        "duplicate_rows": int(duplicates.sum()),
        "duplicate_frauds": int((pd.to_numeric(df.loc[duplicates, F.LABEL_COLUMN], errors="coerce") == 1).sum()),
        "out_of_range_values": out_of_range,
        "rows_clean": rows,
        "frauds": frauds,
        "fraud_rate": frauds / rows if rows else 0.0,
        "genuine_per_fraud": (rows - frauds) / frauds if frauds else None,
        "time_span_hours": float((data["Time"].max() - data["Time"].min()) / 3600.0),
        "hourly": hourly.reset_index(),
        "period_fraud_rates": period_rates,
        "amount": amount,
        "separation": separation,
        "max_pca_correlation": {"pair": f"{F.PCA_COLUMNS[i]} & {F.PCA_COLUMNS[j]}", "value": float(corr[i, j])},
        "amount_top_correlations": [(k, round(float(v), 3)) for k, v in amount_corr.head(3).items()],
    }


def _pct(x: float, digits: int = 3) -> str:
    return f"{x * 100:.{digits}f}%"


def render(r: Dict[str, Any], source: str) -> str:
    """The report as Markdown: findings, then what each one means for the model."""
    top = r["separation"][:8]
    weak = r["separation"][-3:]
    hourly = r["hourly"]
    busiest = hourly.sort_values("transactions", ascending=False).iloc[0]
    quiet = hourly[hourly["transactions"] > 0].sort_values("transactions").iloc[0]
    riskiest = hourly[hourly["transactions"] >= 100].sort_values("fraud_rate", ascending=False).iloc[0]
    amt_g, amt_f = r["amount"]["genuine"], r["amount"]["fraud"]
    periods = r["period_fraud_rates"]

    lines = [
        "# Data exploration",
        "",
        f"Source: {source}. Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by `make explore`.",
        "",
        "## 1. Shape and schema",
        "",
        f"- {r['rows_raw']:,} rows and {r['columns']} columns: `Time`, `V1`-`V28` (PCA components), "
        f"`Amount` and the label `Class`."
        + (f" Extra columns ignored: {', '.join(r['extra_columns'])}." if r["extra_columns"] else ""),
        "",
        "## 2. Quality",
        "",
        "| Check | Found |",
        "| --- | --- |",
        f"| Missing values | {r['missing_values']:,}"
        + (f" (most in `{r['worst_missing_column']}`)" if r["worst_missing_column"] else "")
        + " |",
        f"| Values that are not numbers | {r['non_numeric_values']:,} |",
        f"| Labels other than 0 or 1 | {r['invalid_labels']:,} |",
        f"| Exact duplicate rows | {r['duplicate_rows']:,} ({r['duplicate_frauds']:,} of them frauds) |",
        f"| Values outside the sanity ranges | {r['out_of_range_values']:,} |",
        f"| Rows left for the numbers below | {r['rows_clean']:,} |",
        "",
        "## 3. Class balance",
        "",
        f"- {r['frauds']:,} frauds out of {r['rows_clean']:,} transactions: **{_pct(r['fraud_rate'])}**, "
        f"or one fraud for every {r['genuine_per_fraud']:,.0f} genuine transactions.",
        "",
        "## 4. Time",
        "",
        f"- `Time` counts seconds from the first transaction; the data covers {r['time_span_hours']:.1f} hours.",
        f"- Busiest hour of day: {int(busiest['hour']):02d}:00 ({int(busiest['transactions']):,} transactions); "
        f"quietest: {int(quiet['hour']):02d}:00 ({int(quiet['transactions']):,}).",
        f"- Highest fraud rate: {int(riskiest['hour']):02d}:00, at {_pct(riskiest['fraud_rate'], 2)} "
        "(hours with at least 100 transactions; full table in `hourly.csv`).",
        "- Fraud rate in the pipeline's time split: " + ", ".join(f"{k} {_pct(v)}" for k, v in periods.items()) + ".",
        "",
        "## 5. Amount",
        "",
        "| | Median | Mean | 95th percentile | Max | Share at 0 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, a in (("Genuine", amt_g), ("Fraud", amt_f)):
        lines.append(
            f"| {name} | {a['median']:,.2f} | {a['mean']:,.2f} | {a['p95']:,.2f} | {a['max']:,.2f} | "
            f"{_pct(a['zero_share'], 1)} |"
        )
    lines += [
        "",
        "## 6. Which features separate fraud on their own",
        "",
        "Single-feature AUC: 0.5 means no better than chance, 1.0 means perfect separation. "
        "Full table in `feature_separation.csv`.",
        "",
        "| Feature | Single-feature AUC | Frauds sit | Genuine median | Fraud median |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in top:
        lines.append(
            f"| `{s['feature']}` | {s['single_feature_auc']:.3f} | {s['fraud_is']} | "
            f"{s['genuine_median']:,.3f} | {s['fraud_median']:,.3f} |"
        )
    lines += [
        "",
        "Weakest: " + ", ".join(f"`{s['feature']}` ({s['single_feature_auc']:.3f})" for s in weak) + ".",
        "",
        "## 7. Correlation",
        "",
        f"- Largest correlation between two PCA components: {r['max_pca_correlation']['pair']}, "
        f"{r['max_pca_correlation']['value']:.3f}.",
        "- `Amount` correlates most with " + ", ".join(f"`{k}` ({v})" for k, v in r["amount_top_correlations"]) + ".",
        "",
        "## What this means for the next steps",
        "",
        "| Finding | Decision | Where |",
        "| --- | --- | --- |",
        f"| Fraud is {_pct(r['fraud_rate'], 2)} of rows | Accuracy is useless (always answering 'genuine' "
        f"scores {_pct(1 - r['fraud_rate'], 1)}); measure **PR-AUC**, weight frauds with `scale_pos_weight`, "
        "choose the decision threshold on validation data | `evaluate.py`, `hyperparameters.py` |",
        "| Duplicates, missing and invalid values can occur | Check every new data version and **fail the "
        "pipeline** above set limits; drop exact duplicates; reject bad rows | `preprocess.py`, `features.py` |",
        "| `Time` is seconds since the extract began | Not a feature as is; keep only the **hour of day**, "
        "encoded as sine and cosine | `features.py` |",
        "| Transactions are ordered in time | **Split by time** (train on the past, test on the future), "
        "never at random | `preprocess.py` |",
        "| `Amount` is very skewed | Keep it raw: gradient-boosted trees split on thresholds, so scaling "
        "or logs change nothing | `features.py` |",
        f"| A few components ({', '.join(s['feature'] for s in top[:4])}) separate fraud strongly; "
        "PCA components are uncorrelated | Keep all 28 components and let XGBoost weigh them; expect "
        "those features at the top of the model's explanations | `pipeline.py`, demo app |",
        "| Distributions can move over time | Save each feature's distribution as a **baseline** and "
        "compare live traffic to it (PSI) | `preprocess.py`, `drift_monitor.py` |",
        "",
    ]
    return "\n".join(lines)


def write(report: Dict[str, Any], out_dir: str, source: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "summary.md")
    with open(path, "w") as fh:
        fh.write(render(report, source))
    pd.DataFrame(report["separation"]).to_csv(os.path.join(out_dir, "feature_separation.csv"), index=False)
    report["hourly"].to_csv(os.path.join(out_dir, "hourly.csv"), index=False, float_format="%.6f")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Explore the raw transactions (step 1)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--file", default=None, help=f"CSV to explore (default {DEFAULT_FILE})")
    group.add_argument("--generate", action="store_true", help="explore synthetic data instead")
    parser.add_argument("--rows", type=int, default=284_807, help="rows to generate with --generate")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    if args.generate:
        df, source = generate(rows=args.rows, seed=42), "synthetic data"
    else:
        path = args.file or DEFAULT_FILE
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found: download it (Step 3.2) or use --generate.")
        df, source = pd.read_csv(path), os.path.basename(path)

    report = explore(df)
    path = write(report, args.out, source)
    sep = report["separation"]
    print(f"Explored {report['rows_raw']:,} rows from {source}")
    print(f"  frauds: {report['frauds']:,} ({_pct(report['fraud_rate'])})")
    print(f"  exact duplicates: {report['duplicate_rows']:,}; missing values: {report['missing_values']:,}")
    print(f"  time span: {report['time_span_hours']:.1f} hours")
    print(f"  strongest single features: {', '.join(s['feature'] for s in sep[:4])}")
    print(f"Report: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
