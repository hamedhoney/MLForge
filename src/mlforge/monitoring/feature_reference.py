import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from mlforge.monitoring.feature_histograms import (
    FEATURE_SCHEMAS,
    bin_features,
)


def dataset_sha256(path: Path) -> str:
    """Calculate the dataset's SHA-256 fingerprint."""
    digest = hashlib.sha256()

    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def build_reference(
    dataframe: pd.DataFrame,
    *,
    reference_id: str,
    dataset_hash: str,
) -> dict:
    """Build aggregate histograms using fixed production bins."""
    if dataframe.empty:
        raise ValueError("Reference dataset must not be empty")

    missing = set(FEATURE_SCHEMAS) - set(dataframe.columns)

    if missing:
        raise ValueError(f"Missing reference features: {sorted(missing)}")

    features = {}

    for name, schema in FEATURE_SCHEMAS.items():
        bin_count = (
            len(schema.bins) + 2 if schema.kind == "numeric" else len(schema.bins) + 1
        )

        features[name] = {
            "bins": list(range(bin_count)),
            "counts": [0] * bin_count,
            "method": ("psi" if schema.kind == "numeric" else "js"),
        }

    for row in dataframe[list(FEATURE_SCHEMAS)].to_dict(orient="records"):
        binned = bin_features(row)

        for name, index in binned.items():
            features[name]["counts"][index] += 1

    return {
        "schema_version": 1,
        "reference_id": reference_id,
        "dataset_sha256": dataset_hash,
        "created_at": datetime.now(UTC).isoformat(),
        "sample_count": len(dataframe),
        "features": features,
    }


def main() -> None:
    """Generate a versioned reference histogram JSON file."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--reference-id",
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    dataframe = pd.read_csv(args.dataset)

    reference = build_reference(
        dataframe,
        reference_id=args.reference_id,
        dataset_hash=dataset_sha256(args.dataset),
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(reference, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Reference generated: {args.output} ({reference['sample_count']} samples)")


if __name__ == "__main__":
    main()
