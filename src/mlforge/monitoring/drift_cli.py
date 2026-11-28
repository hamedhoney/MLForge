import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from mlforge.monitoring.distribution_drift import (
    DriftStatus,
    evaluate_drift,
)


def load_histograms(path: Path) -> dict:
    """Load and validate a histogram document."""
    data = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(data, dict):
        raise ValueError("Invalid histogram document")

    if data.get("schema_version") != 1:
        raise ValueError("Unsupported histogram schema")

    if not isinstance(data.get("features"), dict):
        raise ValueError("Missing histogram features")

    return data


def compare_histograms(
    reference: dict,
    current: dict,
) -> dict:
    """Compare histograms with identical bin definitions."""
    if reference.get("schema_version") != 1:
        raise ValueError("Invalid reference schema")

    if current.get("schema_version") != 1:
        raise ValueError("Invalid current schema")

    reference_features = reference["features"]
    current_features = current["features"]

    if set(reference_features) != set(current_features):
        raise ValueError("Feature schemas do not match")

    results = []

    for name in sorted(reference_features):
        baseline = reference_features[name]
        observed = current_features[name]

        if baseline["bins"] != observed["bins"]:
            raise ValueError(f"Histogram bins differ for {name}")

        if baseline["method"] != observed["method"]:
            raise ValueError(f"Drift methods differ for {name}")

        result = evaluate_drift(
            feature=name,
            reference=baseline["counts"],
            current=observed["counts"],
            method=baseline["method"],
        )

        results.append(result.to_dict())

    return {
        "schema_version": 1,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "reference_id": reference.get("reference_id"),
        "model_version": current.get("model_version"),
        "feature_count": len(results),
        "critical_count": sum(
            result["status"] == DriftStatus.CRITICAL for result in results
        ),
        "warning_count": sum(
            result["status"] == DriftStatus.WARNING for result in results
        ),
        "insufficient_data_count": sum(
            result["status"] == DriftStatus.INSUFFICIENT_DATA for result in results
        ),
        "results": results,
    }


def main() -> None:
    """Run a histogram comparison from the command line."""
    parser = argparse.ArgumentParser(description="MLForge distribution drift detection")

    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--current",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("drift-report.json"),
    )

    args = parser.parse_args()

    report = compare_histograms(
        load_histograms(args.reference),
        load_histograms(args.current),
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
