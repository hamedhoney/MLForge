import argparse
import json
import os
from pathlib import Path

from mlforge.monitoring.alert_storage import persist_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Persist MLForge monitoring results")

    parser.add_argument(
        "--report",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--run-id",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    result = persist_report(
        run_id=args.run_id,
        report_path=args.report,
    )

    print(json.dumps(result, indent=2))

    with open(
        os.environ["GITHUB_STEP_SUMMARY"],
        "a",
        encoding="utf-8",
    ) as output:
        output.write("\n## Persistent Monitoring Evaluation\n\n")
        output.write("| Property | Value |\n")
        output.write("|---|---|\n")

        for key in (
            "evaluation_id",
            "status",
            "alert_count",
            "evaluated_rules",
            "inserted",
        ):
            output.write(f"| {key} | {result[key]} |\n")


if __name__ == "__main__":
    main()
