import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import create_engine, text

from mlforge.monitoring.drift_cli import compare_histograms
from mlforge.monitoring.feature_histograms import FEATURE_SCHEMAS

VERSION_PATTERN = re.compile(r"^v\d+\.\d+\.\d+$")


def collect_production_histograms(
    database_url: str,
    *,
    model_version: str,
    days: int = 30,
    end_at: datetime | None = None,
) -> dict:
    """Read aggregate feature counts for completed UTC days."""
    if not VERSION_PATTERN.fullmatch(model_version):
        raise ValueError("Invalid model version")

    if not 1 <= days <= 365:
        raise ValueError("days must be between 1 and 365")

    now = end_at or datetime.now(UTC)

    if now.tzinfo is None:
        raise ValueError("end_at must be timezone-aware")

    end_day = now.astimezone(UTC).date()
    start_day = end_day - timedelta(days=days)

    engine = create_engine(
        database_url,
        pool_pre_ping=True,
        pool_recycle=300,
    )

    try:
        # SQLite has no default "public" schema.
        # Production PostgreSQL uses public.feature_histogram_counts.
        if engine.dialect.name == "sqlite":
            table_name = "feature_histogram_counts"
        elif engine.dialect.name == "postgresql":
            table_name = "public.feature_histogram_counts"
        else:
            raise ValueError("Unsupported database dialect")

        # table_name is selected from fixed trusted constants.
        query = text(
            f"""
            SELECT
                feature_name,
                bin_index,
                SUM(count) AS observations
            FROM {table_name}
            WHERE model_version = :version
              AND observation_day >= :start_day
              AND observation_day < :end_day
            GROUP BY feature_name, bin_index
            ORDER BY feature_name, bin_index
            """
        )

        with engine.connect() as connection:
            rows = (
                connection.execute(
                    query,
                    {
                        "version": model_version,
                        "start_day": start_day,
                        "end_day": end_day,
                    },
                )
                .mappings()
                .all()
            )

    finally:
        engine.dispose()

    features = {}

    for name, schema in FEATURE_SCHEMAS.items():
        count = (
            len(schema.bins) + 2 if schema.kind == "numeric" else len(schema.bins) + 1
        )

        features[name] = {
            "bins": list(range(count)),
            "counts": [0] * count,
            "method": ("psi" if schema.kind == "numeric" else "js"),
        }

    for row in rows:
        name = row["feature_name"]

        if name not in features:
            raise ValueError(f"Unknown production feature: {name}")

        index = int(row["bin_index"])
        counts = features[name]["counts"]

        if not 0 <= index < len(counts):
            raise ValueError(f"Invalid histogram bin for {name}: {index}")

        value = int(row["observations"])

        if value < 0:
            raise ValueError("Negative histogram count")

        counts[index] = value

    totals = {name: sum(data["counts"]) for name, data in features.items()}

    if len(set(totals.values())) > 1:
        raise ValueError(
            "Incomplete production feature histograms: "
            + json.dumps(totals, sort_keys=True)
        )

    return {
        "schema_version": 1,
        "model_version": model_version,
        "window_start": start_day.isoformat(),
        "window_end_exclusive": end_day.isoformat(),
        "sample_count": next(iter(totals.values()), 0),
        "features": features,
    }


def evaluate_feature_drift(
    reference: dict,
    production: dict,
) -> dict:
    """Evaluate PSI and JS divergence with sample safeguards."""
    if reference.get("schema_version") != 1:
        raise ValueError("Invalid reference schema")

    if not reference.get("dataset_sha256"):
        raise ValueError("Missing dataset provenance")

    if not reference.get("reference_id"):
        raise ValueError("Missing reference identifier")

    report = compare_histograms(reference, production)

    report["dataset_sha256"] = reference["dataset_sha256"]
    report["production_sample_count"] = production["sample_count"]
    report["reference_sample_count"] = reference["sample_count"]
    report["window_start"] = production["window_start"]
    report["window_end_exclusive"] = production["window_end_exclusive"]

    report["overall_status"] = "stable"

    if report["critical_count"]:
        report["overall_status"] = "critical"
    elif report["warning_count"]:
        report["overall_status"] = "warning"
    elif report["insufficient_data_count"]:
        report["overall_status"] = "insufficient_data"

    return report


def save_report(report: dict, output: Path) -> None:
    """Write a reproducible JSON report."""
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
