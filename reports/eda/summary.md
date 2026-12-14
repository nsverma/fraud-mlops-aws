# Data exploration

Source: creditcard.csv. Generated 2026-12-14 18:14 UTC by `make explore`.

## 1. Shape and schema

- 284,807 rows and 31 columns: `Time`, `V1`-`V28` (PCA components), `Amount` and the label `Class`.

## 2. Quality

| Check | Found |
| --- | --- |
| Missing values | 0 |
| Values that are not numbers | 0 |
| Labels other than 0 or 1 | 0 |
| Exact duplicate rows | 1,081 (19 of them frauds) |
| Values outside the sanity ranges | 0 |
| Rows left for the numbers below | 284,807 |

## 3. Class balance

- 492 frauds out of 284,807 transactions: **0.173%**, or one fraud for every 578 genuine transactions.

## 4. Time

- `Time` counts seconds from the first transaction; the data covers 48.0 hours.
- Busiest hour of day: 21:00 (17,703 transactions); quietest: 04:00 (2,209).
- Highest fraud rate: 02:00, at 1.71% (hours with at least 100 transactions; full table in `hourly.csv`).
- Fraud rate in the pipeline's time split: train (first 70%) 0.193%, validation (next 15%) 0.131%, test (last 15%) 0.122%.

## 5. Amount

| | Median | Mean | 95th percentile | Max | Share at 0 |
| --- | --- | --- | --- | --- | --- |
| Genuine | 22.00 | 88.29 | 364.41 | 25,691.16 | 0.6% |
| Fraud | 9.25 | 122.21 | 640.90 | 2,125.87 | 5.5% |

## 6. Which features separate fraud on their own

Single-feature AUC: 0.5 means no better than chance, 1.0 means perfect separation. Full table in `feature_separation.csv`.

| Feature | Single-feature AUC | Frauds sit | Genuine median | Fraud median |
| --- | --- | --- | --- | --- |
| `V14` | 0.949 | lower | 0.052 | -6.730 |
| `V4` | 0.938 | higher | -0.022 | 4.177 |
| `V12` | 0.937 | lower | 0.142 | -5.503 |
| `V11` | 0.918 | higher | -0.035 | 3.586 |
| `V10` | 0.914 | lower | -0.092 | -4.579 |
| `V3` | 0.912 | lower | 0.182 | -5.075 |
| `V2` | 0.855 | higher | 0.064 | 2.718 |
| `V16` | 0.847 | lower | 0.067 | -3.550 |

Weakest: `V13` (0.525), `V15` (0.520), `V22` (0.514).

## 7. Correlation

- Largest correlation between two PCA components: V12 & V13, 0.000.
- `Amount` correlates most with `V2` (0.531), `V7` (0.397), `V5` (0.386).

## What this means for the next steps

| Finding | Decision | Where |
| --- | --- | --- |
| Fraud is 0.17% of rows | Accuracy is useless (always answering 'genuine' scores 99.8%); measure **PR-AUC**, weight frauds with `scale_pos_weight`, choose the decision threshold on validation data | `evaluate.py`, `hyperparameters.py` |
| Duplicates, missing and invalid values can occur | Check every new data version and **fail the pipeline** above set limits; drop exact duplicates; reject bad rows | `preprocess.py`, `features.py` |
| `Time` is seconds since the extract began | Not a feature as is; keep only the **hour of day**, encoded as sine and cosine | `features.py` |
| Transactions are ordered in time | **Split by time** (train on the past, test on the future), never at random | `preprocess.py` |
| `Amount` is very skewed | Keep it raw: gradient-boosted trees split on thresholds, so scaling or logs change nothing | `features.py` |
| A few components (V14, V4, V12, V11) separate fraud strongly; PCA components are uncorrelated | Keep all 28 components and let XGBoost weigh them; expect those features at the top of the model's explanations | `pipeline.py`, demo app |
| Distributions can move over time | Save each feature's distribution as a **baseline** and compare live traffic to it (PSI) | `preprocess.py`, `drift_monitor.py` |
