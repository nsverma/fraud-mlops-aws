"""Run the drift monitor now (instead of waiting for the hourly schedule).

    python -m scripts.run_drift_check
    python -m scripts.run_drift_check --window-hours 2 --min-records 100

Prints the drift summary and the current state of the drift alarm.
"""

from __future__ import annotations

import argparse
import json
import sys

import boto3

from src import config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--window-hours", type=int)
    parser.add_argument("--min-records", type=int)
    args = parser.parse_args(argv)

    event = {}
    if args.window_hours:
        event["window_hours"] = args.window_hours
    if args.min_records:
        event["min_records"] = args.min_records

    region = config.region()
    resp = boto3.client("lambda", region_name=region).invoke(
        FunctionName=config.DRIFT_FUNCTION_NAME, Payload=json.dumps(event).encode("utf-8")
    )
    result = json.loads(resp["Payload"].read())
    print(json.dumps(result, indent=2, default=str))

    alarm_name = f"{config.PROJECT}-drift-prod"
    alarms = boto3.client("cloudwatch", region_name=region).describe_alarms(AlarmNames=[alarm_name])["MetricAlarms"]
    if alarms:
        alarm = alarms[0]
        print(f"\nAlarm {alarm_name}: {alarm['StateValue']} (threshold {alarm['Threshold']})")
        print("The alarm uses a one-hour period, so it can take up to an hour to change state.")
        print(
            "To test the retraining loop right now:\n"
            f"  aws cloudwatch set-alarm-state --alarm-name {alarm_name} "
            '--state-value ALARM --state-reason "manual drift test"'
        )
    return 1 if resp.get("FunctionError") else 0


if __name__ == "__main__":
    sys.exit(main())
