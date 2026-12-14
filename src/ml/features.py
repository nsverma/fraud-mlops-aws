"""Single source of truth for the fraud-detection feature contract.

Pure Python (standard library only) because the SAME code runs in three places,
and all three must turn a transaction into exactly the same numbers:

1. the SageMaker Processing job (``preprocess.py``) that builds training data,
2. the inference API Lambda, which encodes live transactions for the endpoint,
3. the drift-monitor Lambda, which compares live traffic with the training
   baseline using the Population Stability Index (PSI).

Sharing one implementation prevents training/serving skew.

Raw schema = the Kaggle / ULB "Credit Card Fraud Detection" dataset:
``Time`` (seconds since the first transaction), ``V1`` ... ``V28`` (PCA
components), ``Amount`` and, in training data only, the label ``Class``.

Compatible with Python 3.8+ (SageMaker scikit-learn container) and 3.12 (Lambda).
"""

from __future__ import annotations

import bisect
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

# ---------------------------------------------------------------------------
# Raw schema
# ---------------------------------------------------------------------------

LABEL_COLUMN = "Class"
ID_COLUMN = "transaction_id"  # optional, passed through by the API; not a feature
PCA_COLUMNS: List[str] = [f"V{i}" for i in range(1, 29)]
RAW_FEATURE_COLUMNS: List[str] = ["Time"] + PCA_COLUMNS + ["Amount"]

# Inclusive sanity ranges. The real data spans roughly -114..121 on the PCA
# components, 0..25,691 on Amount and 0..172,792 on Time.
RANGES: Dict[str, tuple] = {"Time": (0.0, 1e9), "Amount": (0.0, 100_000.0)}
RANGES.update({c: (-250.0, 250.0) for c in PCA_COLUMNS})

# Clients may send "amount", "v14", "TIME"...: map any casing to the canonical name.
_CANONICAL = {c.lower(): c for c in RAW_FEATURE_COLUMNS}

SECONDS_PER_DAY = 86_400.0

# ---------------------------------------------------------------------------
# Encoded feature vector (what the model sees). ORDER MATTERS.
# ---------------------------------------------------------------------------

FEATURE_NAMES: List[str] = PCA_COLUMNS + ["amount", "hour_sin", "hour_cos"]  # all numeric


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip().lower() in {"", "nan", "null", "none"}:
        return True
    return False


def _to_float(value: Any) -> Optional[float]:
    if _is_missing(value) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def normalize_record(raw: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Return {canonical column: float or None} for the 30 raw feature columns.

    Keys are matched case-insensitively; unknown keys (such as transaction_id)
    are ignored. Missing or non-numeric values become None.
    """
    by_name: Dict[str, Any] = {}
    for key, value in raw.items():
        canonical = _CANONICAL.get(str(key).strip().lower())
        if canonical is not None:
            by_name[canonical] = value
    return {col: _to_float(by_name.get(col)) for col in RAW_FEATURE_COLUMNS}


def validate_record(rec: Dict[str, Optional[float]]) -> List[str]:
    """Human-readable problems with a normalised record (empty list = valid)."""
    errors: List[str] = []
    missing = [c for c in RAW_FEATURE_COLUMNS if rec.get(c) is None]
    if missing:
        shown = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
        errors.append(f"missing or not a number: {shown}")
    for col, (low, high) in RANGES.items():
        value = rec.get(col)
        if value is not None and not (low <= value <= high):
            errors.append(f"{col}: {value} outside [{low:g}, {high:g}]")
    return errors


def encode_record(rec: Dict[str, Optional[float]]) -> List[float]:
    """Encode a valid normalised record. Output order is :data:`FEATURE_NAMES`.

    ``Time`` itself is not a feature: it counts seconds from the start of the
    data extract, which means nothing for a live transaction. Its time of day
    is kept, encoded on a circle so 23:59 and 00:01 are neighbours.
    """
    hour = (float(rec["Time"]) % SECONDS_PER_DAY) / 3600.0
    angle = 2.0 * math.pi * hour / 24.0
    return [float(rec[c]) for c in PCA_COLUMNS] + [
        float(rec["Amount"]),
        round(math.sin(angle), 6),
        round(math.cos(angle), 6),
    ]


def prepare(raw: Dict[str, Any]) -> List[float]:
    """normalise -> validate -> encode. Raises ``ValueError`` on invalid input."""
    rec = normalize_record(raw)
    errors = validate_record(rec)
    if errors:
        raise ValueError("; ".join(errors))
    return encode_record(rec)


def to_csv_line(vector: Sequence[float]) -> str:
    """Format a feature vector as one CSV line for the XGBoost endpoint."""
    return ",".join(_fmt(v) for v in vector)


def _fmt(value: float) -> str:
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return repr(round(value, 6))


# ---------------------------------------------------------------------------
# Baseline profile + Population Stability Index (drift detection)
# ---------------------------------------------------------------------------

PSI_EPSILON = 1e-4


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile of an already sorted list."""
    if not sorted_values:
        raise ValueError("cannot take a quantile of an empty list")
    pos = (len(sorted_values) - 1) * q
    lower, upper = int(math.floor(pos)), int(math.ceil(pos))
    if lower == upper:
        return float(sorted_values[lower])
    weight = pos - lower
    return float(sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight)


def build_profile(
    rows: Iterable[Sequence[float]],
    feature_names: Sequence[str] = FEATURE_NAMES,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Summarise the training feature distribution for later drift checks.

    Every feature is binned at its training deciles, so each baseline bin holds
    about 10% of rows.
    """
    rows = [list(r) for r in rows]
    if not rows:
        raise ValueError("cannot build a profile from zero rows")
    n = len(rows)
    profile: Dict[str, Any] = {"version": 1, "n_rows": n, "n_bins": n_bins, "features": {}}
    for j, name in enumerate(feature_names):
        column = [float(r[j]) for r in rows]
        ordered = sorted(column)
        cuts = sorted({round(_quantile(ordered, i / n_bins), 6) for i in range(1, n_bins)})
        counts = [0] * (len(cuts) + 1)
        for v in column:
            counts[bisect.bisect_right(cuts, v)] += 1
        profile["features"][name] = {
            "cuts": cuts,
            "proportions": [c / n for c in counts],
            "mean": sum(column) / n,
        }
    return profile


def _psi(expected: Sequence[float], actual: Sequence[float]) -> float:
    total = 0.0
    for e, a in zip(expected, actual):
        e = max(e, PSI_EPSILON)
        a = max(a, PSI_EPSILON)
        total += (a - e) * math.log(a / e)
    return total


def compute_drift(
    profile: Dict[str, Any],
    rows: Iterable[Sequence[float]],
    feature_names: Sequence[str] = FEATURE_NAMES,
    psi_threshold: float = 0.2,
) -> Dict[str, Any]:
    """Compare live rows with the baseline profile using PSI per feature.

    PSI = sum over bins of (actual% - expected%) * ln(actual% / expected%).
    Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift.
    """
    rows = [list(r) for r in rows]
    n = len(rows)
    if n == 0:
        raise ValueError("no rows to compare")
    result: Dict[str, Any] = {"n_rows": n, "psi_threshold": psi_threshold, "features": {}}
    drifted = 0
    for j, name in enumerate(feature_names):
        spec = profile["features"][name]
        column = [float(r[j]) for r in rows]
        counts = [0] * (len(spec["cuts"]) + 1)
        for v in column:
            counts[bisect.bisect_right(spec["cuts"], v)] += 1
        actual = [c / n for c in counts]
        expected = spec["proportions"]
        extra = {"baseline_mean": spec.get("mean"), "current_mean": sum(column) / n}
        psi = _psi(expected, actual)
        is_drifted = psi > psi_threshold
        drifted += int(is_drifted)
        result["features"][name] = dict(psi=round(psi, 6), drifted=is_drifted, **extra)
    result["drifted_features"] = drifted
    result["drifted_share"] = drifted / len(feature_names)
    result["max_psi"] = max(f["psi"] for f in result["features"].values())
    return result
