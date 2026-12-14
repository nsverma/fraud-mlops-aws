"""Send transactions to a stage's fraud-scoring API to create inference logs.

    python -m scripts.simulate_traffic --stage prod --rows 500 --file data/creditcard.csv
    python -m scripts.simulate_traffic --stage prod --rows 3000 --file data/creditcard.csv --drift
    python -m scripts.simulate_traffic --stage prod --rows 500        # synthetic transactions

The drift monitor then compares these logs with the training baseline.
"""

from __future__ import annotations

import argparse
import statistics
import sys

from scripts.api_client import ApiClient, frame_to_transactions, sample_transactions


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=["staging", "prod"], default="prod")
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--file", help="replay transactions from this CSV instead of synthetic ones")
    parser.add_argument("--drift", action="store_true", help="apply the market-shift transform")
    args = parser.parse_args(argv)

    transactions = frame_to_transactions(sample_transactions(args.rows, args.seed, args.drift, args.file))
    client = ApiClient(args.stage)
    scores, flagged = [], 0
    for i in range(0, len(transactions), args.batch_size):
        resp = client.score(transactions[i : i + args.batch_size])
        if resp.get("statusCode") != 200:
            print(f"batch {i // args.batch_size}: {resp}")
            return 1
        scores.extend(p["fraud_probability"] for p in resp["predictions"])
        flagged += sum(p["is_fraud"] for p in resp["predictions"])
        print(f"  sent {min(i + args.batch_size, len(transactions))}/{len(transactions)}", end="\r")
    print(
        f"\nSent {len(scores)} transactions to {client.function_name} (drift={args.drift}); "
        f"flagged {flagged} as fraud; median score {statistics.median(scores):.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
