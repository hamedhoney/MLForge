import argparse
import json
import os
import re
from pathlib import Path

from sklearn.model_selection import train_test_split

from mlforge.config import DEFAULT_CONFIG
from mlforge.data.loader import download_dataset, load_dataset
from mlforge.data.provenance import sha256_file
from mlforge.monitoring.feature_drift import (
    collect_production_histograms,
    evaluate_feature_drift,
    save_report,
)
from mlforge.monitoring.feature_reference import build_reference


def get_database_url() -> str:
    """Read the existing Neon connection from GitHub Actions."""
    url = os.getenv("MLFORGE_AUDIT_DATABASE_URL") or os.getenv("DATABASE_URL", "")

    if url.startswith("postgresql://"):
        url = url.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1,
        )

    if not url.startswith("postgresql+psycopg://"):
        raise RuntimeError("PostgreSQL connection required")

    return url


def generate_training_reference(
    *,
    model_version: str,
    expected_sha256: str,
    metadata: dict,
) -> dict:
    """Reproduce the original stratified training split."""
    if not re.fullmatch(r"v\d+\.\d+\.\d+", model_version):
        raise ValueError("Invalid model version")

    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("Invalid dataset checksum")

    if metadata.get("dataset_sha256", "").lower() != (expected_sha256.lower()):
        raise ValueError("Release dataset provenance mismatch")

    if metadata.get("random_state") != DEFAULT_CONFIG.random_state:
        raise ValueError("Release random state mismatch")

    dataset_path = download_dataset()
    actual_sha256 = sha256_file(dataset_path)

    if actual_sha256.lower() != expected_sha256.lower():
        raise ValueError("Dataset SHA-256 mismatch")

    X, y = load_dataset()

    X_train, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=DEFAULT_CONFIG.test_size,
        stratify=y,
        random_state=DEFAULT_CONFIG.random_state,
    )

    if metadata.get("train_samples") != len(X_train):
        raise ValueError("Training sample count mismatch")

    if metadata.get("test_samples") != len(X_test):
        raise ValueError("Test sample count mismatch")

    if metadata.get("features") != X.columns.tolist():
        raise ValueError("Model feature schema mismatch")

    return build_reference(
        X_train,
        reference_id=f"{model_version}-training-reference",
        dataset_hash=actual_sha256,
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--version", required=True)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument(
        "--reference-output",
        type=Path,
        default=Path("reports/feature-reference.json"),
    )
    parser.add_argument(
        "--production-output",
        type=Path,
        default=Path("reports/production-histograms.json"),
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=Path("reports/feature-drift.json"),
    )

    args = parser.parse_args()

    expected_sha256 = os.environ["MLFORGE_DATASET_SHA256"]

    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))

    reference = generate_training_reference(
        model_version=args.version,
        expected_sha256=expected_sha256,
        metadata=metadata,
    )

    production = collect_production_histograms(
        get_database_url(),
        model_version=args.version,
        days=args.days,
    )

    report = evaluate_feature_drift(reference, production)

    save_report(reference, args.reference_output)
    save_report(production, args.production_output)
    save_report(report, args.report_output)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
