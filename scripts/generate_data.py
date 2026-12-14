"""Synthetic stand-in for the Kaggle credit card fraud dataset, plus a drift transform.

Use the real data for your portfolio (see the guide); this generator exists so
the tests and a quick demo can run without a Kaggle download. It produces the
same 31 columns (Time, V1-V28, Amount, Class) with properties modelled on the
public descriptions of the real data:

* about 0.17% fraud by default (``--fraud-rate``)
* PCA-like components centred on 0 with decreasing spread from V1 to V28
* most frauds pushed far out on V14, V17, V12, V10, V3 and V4/V11, as in the
  real data; a minority of "camouflaged" frauds look almost normal, which keeps
  the problem realistically hard
* small typical amounts with a long tail, and a day/night rhythm for genuine
  transactions while fraud is spread more evenly over the day
* a few exact duplicate rows and missing amounts, so cleaning has work to do

    python -m scripts.generate_data --rows 100000 --out data/creditcard_synthetic.csv

``apply_drift`` simulates a shift in the market (bigger amounts, more night-time
activity, changed behaviour on several components). It works on real or
synthetic data and is used by ``upload_data.py --drift`` and
``simulate_traffic.py --drift``.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

PCA = [f"V{i}" for i in range(1, 29)]
SPREAD = np.linspace(1.95, 0.33, 28)  # V1 has the most variance, V28 the least

# Mean shift of the "obvious" frauds, in units of each component's spread.
FRAUD_SHIFT = {
    "V1": -1.6, "V2": 1.5, "V3": -3.0, "V4": 2.6, "V5": -1.4, "V6": -0.8, "V7": -2.6,
    "V9": -1.6, "V10": -3.4, "V11": 2.4, "V12": -4.0, "V14": -4.6, "V16": -3.0,
    "V17": -5.0, "V18": -1.8, "V19": 0.6, "V21": 0.8,
}  # fmt: skip

CAMOUFLAGED_SHARE = 0.2

# Relative activity per hour of day for genuine transactions (quiet at night).
HOURLY = np.array([3, 2, 1.5, 1, 1, 1.5, 3, 5, 7, 8, 8.5, 9, 9, 9, 9, 8.5, 8.5, 8.5, 8.5, 8, 7.5, 7, 6, 4.5])


def _times(rng: np.random.Generator, n: int, weights: np.ndarray) -> np.ndarray:
    day = rng.integers(0, 2, size=n)
    hour = rng.choice(24, size=n, p=weights / weights.sum())
    return (day * 86_400 + hour * 3_600 + rng.integers(0, 3_600, size=n)).astype(float)


def generate(rows: int = 100_000, seed: int = 42, fraud_rate: float = 0.00172, messy: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_fraud = max(1, int(round(rows * fraud_rate)))
    n_legit = rows - n_fraud

    # Heavy-tailed components: Student-t with 5 degrees of freedom, scaled.
    t_scale = np.sqrt(3.0 / 5.0)  # t(5) has variance 5/3
    legit = rng.standard_t(5, size=(n_legit, 28)) * t_scale * SPREAD
    shift = np.array([FRAUD_SHIFT.get(c, 0.0) for c in PCA]) * SPREAD

    # Most frauds are far from normal behaviour; a "camouflaged" minority mimics
    # genuine customers (same spread, amounts and hours), which caps recall.
    camouflaged = rng.random(n_fraud) < CAMOUFLAGED_SHARE
    spread = np.where(camouflaged, 1.0, 1.8)[:, None]
    strength = np.where(camouflaged, rng.uniform(0.0, 0.3, n_fraud), rng.uniform(0.5, 1.3, n_fraud))
    fraud = rng.standard_t(5, size=(n_fraud, 28)) * t_scale * SPREAD * spread + strength[:, None] * shift

    legit_amount = np.round(np.exp(rng.normal(3.0, 1.35, n_legit)), 2)
    small = rng.random(n_fraud) < 0.45  # card testing: tiny amounts
    fraud_amount = np.where(small, rng.choice([0.0, 0.76, 1.0, 1.18], n_fraud), np.exp(rng.normal(4.2, 1.2, n_fraud)))
    fraud_amount = np.where(camouflaged, np.exp(rng.normal(3.0, 1.35, n_fraud)), fraud_amount)
    fraud_time = np.where(camouflaged, _times(rng, n_fraud, HOURLY), _times(rng, n_fraud, np.ones(24)))

    df = pd.DataFrame(np.vstack([legit, fraud]), columns=PCA)
    df.insert(0, "Time", np.concatenate([_times(rng, n_legit, HOURLY), fraud_time]))
    df["Amount"] = np.clip(np.concatenate([legit_amount, np.round(fraud_amount, 2)]), 0, 25_000)
    df["Class"] = np.concatenate([np.zeros(n_legit, int), np.ones(n_fraud, int)])
    df = df.sample(frac=1.0, random_state=seed).sort_values("Time", kind="stable").reset_index(drop=True)
    df[PCA] = df[PCA].round(6)

    if messy:
        dupes = df.sample(n=max(1, int(rows * 0.003)), random_state=seed)
        df = pd.concat([df, dupes]).sort_values("Time", kind="stable").reset_index(drop=True)
        missing = rng.choice(len(df), size=max(1, int(len(df) * 0.0005)), replace=False)
        df.loc[missing, "Amount"] = np.nan
    return df


def apply_drift(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Simulate a market shift on real or synthetic transactions (labels untouched)."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    n = len(out)
    out["Amount"] = (out["Amount"] * rng.uniform(2.0, 3.0, n)).round(2)  # pricier basket
    night = rng.random(n) < 0.5  # half the activity moves to the night
    out.loc[night, "Time"] = (out.loc[night, "Time"] // 86_400) * 86_400 + rng.integers(0, 6 * 3_600, int(night.sum()))
    for i, col in enumerate(["V1", "V2", "V3", "V4", "V5", "V6", "V7"]):
        out[col] = out[col] + (1.0 if i % 2 == 0 else -1.0) * 0.9 * float(SPREAD[i])
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic credit card transactions.")
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraud-rate", type=float, default=0.00172)
    parser.add_argument("--drift", action="store_true", help="apply the market-shift transform")
    parser.add_argument("--clean", action="store_true", help="skip injected duplicates and missing values")
    parser.add_argument("--out", default="data/creditcard_synthetic.csv")
    args = parser.parse_args(argv)

    df = generate(args.rows, args.seed, args.fraud_rate, messy=not args.clean)
    if args.drift:
        df = apply_drift(df, args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    frauds = int(df["Class"].sum())
    print(f"Wrote {len(df)} transactions to {args.out}: {frauds} frauds ({frauds / len(df):.3%}), drift={args.drift}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
