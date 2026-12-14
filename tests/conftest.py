import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for path in (ROOT, os.path.join(ROOT, "src", "ml"), os.path.join(ROOT, "src", "lambdas")):
    if path not in sys.path:
        sys.path.insert(0, path)

# Never talk to real AWS from tests.
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
os.environ.setdefault("AWS_REGION", "us-east-1")
os.environ["AWS_ACCESS_KEY_ID"] = "testing"
os.environ["AWS_SECRET_ACCESS_KEY"] = "testing"
os.environ["AWS_SESSION_TOKEN"] = "testing"
os.environ["SAGEMAKER_SUPPRESS_V2_WARNING"] = "1"
os.environ["SAGEMAKER_USER_CONFIG_OVERRIDE"] = os.path.join(os.path.dirname(__file__), "sagemaker_test_config.yaml")

# The SageMaker SDK sends usage telemetry over HTTPS; tests must stay offline.
try:
    import sagemaker.telemetry.telemetry_logging as _telemetry

    _telemetry._requests_helper = lambda *args, **kwargs: None
except Exception:  # pragma: no cover - SDK layout changed
    pass

# A richer fraud rate than the real 0.17% keeps every split statistically useful
# while staying small enough for fast tests.
TEST_ROWS = 60_000
TEST_FRAUD_RATE = 0.005


@pytest.fixture(scope="session")
def raw_df():
    from scripts.generate_data import generate

    return generate(rows=TEST_ROWS, seed=42, fraud_rate=TEST_FRAUD_RATE)


@pytest.fixture(scope="session")
def drifted_df():
    from scripts.generate_data import apply_drift, generate

    return apply_drift(generate(rows=20_000, seed=7, fraud_rate=TEST_FRAUD_RATE, messy=False), seed=7)


@pytest.fixture(scope="session")
def processed_dir(tmp_path_factory, raw_df):
    """Run preprocess.py once on generated data and share the output directory."""
    import preprocess

    base = tmp_path_factory.mktemp("processing")
    (base / "input").mkdir()
    raw_df.to_csv(base / "input" / "transactions.csv", index=False)
    assert preprocess.main(["--base-dir", str(base)]) == 0
    return base


def encode(df):
    """Encode dataset rows the way the API does (dict per transaction)."""
    import features as F

    return [F.prepare(r) for r in df[F.RAW_FEATURE_COLUMNS].to_dict(orient="records")]
