"""Integration + behavioural tests against a deployed stage (through the scoring API).

    python -m scripts.integration_test --stage staging
    python -m scripts.integration_test --stage prod --smoke    # quick subset after a prod release

Tests (the "integration testing" box of the software-code pipeline):

1. contract       one transaction -> HTTP 200, one probability in [0, 1], a threshold and model version
2. batch          50 transactions -> 50 probabilities in [0, 1]
3. directional    a textbook fraud pattern is flagged; an ordinary purchase is not
4. invariance     sending "amount"/"v14" instead of "Amount"/"V14" gives the same score
5. validation     a transaction with a missing component is rejected with HTTP 400
6. latency        p95 of 20 warm single-transaction calls under --p95-ms

Exits 1 if any test fails, which stops the deploy workflow before production.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from typing import Callable, List, Tuple

from scripts.api_client import ApiClient, frame_to_transactions, sample_transactions

# An ordinary afternoon purchase: every PCA component at its centre.
NORMAL = {"transaction_id": "TEST-NORMAL", "Time": 50_400, "Amount": 24.5, **{f"V{i}": 0.0 for i in range(1, 29)}}

# The well-known fraud signature of this dataset: strongly negative V14, V17,
# V12, V10, V3, V7 and positive V4, V11, V2, at 3 a.m. with a tiny test amount.
FRAUD_LIKE = dict(
    NORMAL,
    transaction_id="TEST-FRAUD",
    Time=10_800,
    Amount=1.0,
    V1=-3.0, V2=2.5, V3=-6.0, V4=4.5, V5=-2.5, V7=-5.0, V9=-2.5, V10=-5.5,
    V11=3.5, V12=-6.5, V14=-7.5, V16=-4.0, V17=-6.5, V18=-2.0,
)  # fmt: skip


def run_tests(client: ApiClient, smoke: bool, p95_ms: float) -> List[Tuple[str, bool, str]]:
    results: List[Tuple[str, bool, str]] = []

    def check(name: str, fn: Callable[[], str]) -> None:
        try:
            results.append((name, True, fn()))
        except AssertionError as exc:
            results.append((name, False, str(exc)))
        except Exception as exc:  # noqa: BLE001 - report any failure
            results.append((name, False, f"{type(exc).__name__}: {exc}"))

    def contract() -> str:
        resp = client.score([NORMAL])
        assert resp["statusCode"] == 200, resp
        assert len(resp["predictions"]) == 1, resp["predictions"]
        p = resp["predictions"][0]["fraud_probability"]
        assert 0.0 <= p <= 1.0, p
        assert 0.0 < resp["decision_threshold"] < 1.0, resp["decision_threshold"]
        return f"p={p:.4f} threshold={resp['decision_threshold']:.3f} model_version={resp.get('model_version')}"

    def batch() -> str:
        resp = client.score(frame_to_transactions(sample_transactions(50, seed=99)))
        assert resp["statusCode"] == 200, resp
        probs = [p["fraud_probability"] for p in resp["predictions"]]
        assert len(probs) == 50 and all(0.0 <= p <= 1.0 for p in probs), probs
        return f"median p={statistics.median(probs):.4f}"

    def directional() -> str:
        resp = client.score([FRAUD_LIKE, NORMAL])
        fraud, normal = resp["predictions"]
        assert fraud["fraud_probability"] > normal["fraud_probability"], resp["predictions"]
        assert fraud["is_fraud"] and not normal["is_fraud"], resp["predictions"]
        return f"fraud-like={fraud['fraud_probability']:.3f} normal={normal['fraud_probability']:.4f}"

    def invariance() -> str:
        lower = {k.lower() if k != "transaction_id" else k: v for k, v in FRAUD_LIKE.items()}
        a, b = (p["fraud_probability"] for p in client.score([FRAUD_LIKE, lower])["predictions"])
        assert abs(a - b) < 1e-9, f"{a} != {b}"
        return "key casing does not change the score"

    def validation() -> str:
        bad = {k: v for k, v in NORMAL.items() if k != "V14"}
        resp = client.score([bad])
        assert resp["statusCode"] == 400, resp
        return resp["details"][0]["error"][:80]

    def latency() -> str:
        timings = []
        for _ in range(20):
            start = time.perf_counter()
            client.score([NORMAL])
            timings.append((time.perf_counter() - start) * 1000)
        p95 = sorted(timings)[int(0.95 * len(timings)) - 1]
        assert p95 < p95_ms, f"p95 {p95:.0f} ms >= {p95_ms:.0f} ms"
        return f"p50={statistics.median(timings):.0f} ms p95={p95:.0f} ms"

    client.score([NORMAL])  # warm-up (serverless cold start)
    check("contract", contract)
    check("directional", directional)
    if not smoke:
        check("batch", batch)
        check("invariance", invariance)
        check("validation", validation)
        check("latency", latency)
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=["staging", "prod"], required=True)
    parser.add_argument("--smoke", action="store_true", help="only contract + directional")
    parser.add_argument("--p95-ms", type=float, default=2500.0)
    args = parser.parse_args(argv)

    results = run_tests(ApiClient(args.stage), args.smoke, args.p95_ms)
    width = max(len(name) for name, _, _ in results)
    for name, passed, detail in results:
        print(f"{'PASS' if passed else 'FAIL'}  {name:<{width}}  {detail}")
    failed = [name for name, passed, _ in results if not passed]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
