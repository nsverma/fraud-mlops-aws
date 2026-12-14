"""Unit tests for the shared feature contract (src/ml/features.py)."""

import math

import pytest

import features as F
from conftest import encode

GOOD = {"Time": 21_600, "Amount": 149.62, **{f"V{i}": round(0.1 * i - 1.4, 3) for i in range(1, 29)}}


def test_vector_has_31_features_in_order():
    vector = F.prepare(GOOD)
    assert len(vector) == len(F.FEATURE_NAMES) == 31
    named = dict(zip(F.FEATURE_NAMES, vector))
    assert named["V1"] == GOOD["V1"] and named["V28"] == GOOD["V28"]
    assert named["amount"] == 149.62


@pytest.mark.parametrize(
    "seconds,expected_sin,expected_cos",
    [(0, 0.0, 1.0), (21_600, 1.0, 0.0), (43_200, 0.0, -1.0), (86_400 + 21_600, 1.0, 0.0)],
)
def test_time_becomes_hour_of_day_on_a_circle(seconds, expected_sin, expected_cos):
    named = dict(zip(F.FEATURE_NAMES, F.prepare(dict(GOOD, Time=seconds))))
    assert named["hour_sin"] == pytest.approx(expected_sin, abs=1e-6)
    assert named["hour_cos"] == pytest.approx(expected_cos, abs=1e-6)


def test_midnight_neighbours_are_close():
    a = dict(zip(F.FEATURE_NAMES, F.prepare(dict(GOOD, Time=86_340))))  # 23:59
    b = dict(zip(F.FEATURE_NAMES, F.prepare(dict(GOOD, Time=60))))  # 00:01
    assert math.dist((a["hour_sin"], a["hour_cos"]), (b["hour_sin"], b["hour_cos"])) < 0.01


def test_key_casing_and_extra_keys_are_ignored():
    messy = {k.lower(): str(v) for k, v in GOOD.items()}
    messy["transaction_id"] = "T-1"
    messy["merchant"] = "ignored"
    assert F.prepare(messy) == F.prepare(GOOD)


@pytest.mark.parametrize(
    "patch,fragment",
    [
        ({"V14": None}, "V14"),
        ({"Amount": "abc"}, "Amount"),
        ({"Amount": -5}, "Amount"),
        ({"V3": float("nan")}, "V3"),
        ({"V3": float("inf")}, "V3"),
        ({"V7": 900}, "V7"),
        ({"Time": True}, "Time"),
    ],
)
def test_invalid_transactions_are_rejected(patch, fragment):
    with pytest.raises(ValueError, match=fragment):
        F.prepare(dict(GOOD, **patch))


def test_missing_field_list_is_readable():
    with pytest.raises(ValueError, match="missing or not a number"):
        F.prepare({"Time": 1, "Amount": 1})


def test_csv_line_is_compact_and_ordered():
    parts = F.to_csv_line(F.prepare(GOOD)).split(",")
    assert len(parts) == 31
    assert parts[0] == "-1.3" and parts[28] == "149.62"


def test_profile_and_psi_detect_shift(raw_df, drifted_df):
    clean = raw_df.dropna().sample(frac=1.0, random_state=0)  # rows are time-ordered: shuffle first
    base_rows = encode(clean.iloc[:30_000])
    profile = F.build_profile(base_rows)
    assert set(profile["features"]) == set(F.FEATURE_NAMES)
    for spec in profile["features"].values():
        assert math.isclose(sum(spec["proportions"]), 1.0, rel_tol=1e-9)

    stable = F.compute_drift(profile, encode(clean.iloc[30_000:40_000]))
    shifted = F.compute_drift(profile, encode(drifted_df.sample(5_000, random_state=0)))
    assert stable["drifted_share"] == 0.0, stable["max_psi"]
    assert shifted["drifted_share"] >= 0.2  # default alarm threshold: 7+ of 31 features
    for name in ("amount", "V1", "V2", "V3"):
        assert shifted["features"][name]["drifted"], name
