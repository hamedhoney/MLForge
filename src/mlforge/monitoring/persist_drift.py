import argparse
import json
import os
from pathlib import Path

from mlforge.monitoring.drift_storage import persist_drift_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    args = parser.parse_args()

    result = persist_drift_report(
        github_run_id=args.run_id,
        report_path=args.report,
    )

    print(json.dumps(result, indent=2))

    summary = os.getenv("GITHUB_STEP_SUMMARY")

    if summary:
        with open(summary, "a", encoding="utf-8") as output:
            output.write("\n## Persistent Feature Drift History\n\n")
            output.write("| Property | Value |\n")
            output.write("|---|---|\n")

            for key in (
                "evaluation_id",
                "status",
                "feature_count",
                "inserted",
            ):
                output.write(f"| {key} | {result[key]} |\n")


if __name__ == "__main__":
    main()
