import math
import os
import re
import secrets
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Header, HTTPException
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from mlforge.monitoring.storage import InferenceRecord

router = APIRouter(prefix="/monitoring", tags=["monitoring"])

VERSION_PATTERN = re.compile(r"^v\d+\.\d+\.\d+$")


def percentile(values: list[float], quantile: float) -> float | None:
    """Calculate a linearly interpolated percentile."""
    if not values:
        return None

    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lower = math.floor(index)
    upper = math.ceil(index)

    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def aggregate_version(
    session: Session,
    version: str,
    cutoff: datetime,
) -> dict:
    """Aggregate observed predictions for one model version."""
    statement = select(
        func.count(InferenceRecord.id),
        func.avg(InferenceRecord.latency_ms),
        func.avg(InferenceRecord.probability),
        func.avg(InferenceRecord.prediction),
    ).where(
        InferenceRecord.timestamp >= cutoff,
        InferenceRecord.model_version == version,
    )

    count, latency, probability, churn_rate = session.execute(statement).one()

    latency_statement = select(InferenceRecord.latency_ms).where(
        InferenceRecord.timestamp >= cutoff,
        InferenceRecord.model_version == version,
    )

    latencies = list(session.scalars(latency_statement))

    return {
        "model_version": version,
        "predictions": int(count),
        "mean_latency_ms": (float(latency) if latency is not None else None),
        "p95_latency_ms": percentile(latencies, 0.95),
        "mean_probability": (float(probability) if probability is not None else None),
        "predicted_churn_rate": (float(churn_rate) if churn_rate is not None else None),
    }


def compare_models(
    database_url: str,
    *,
    version_a: str,
    version_b: str,
    days: int = 30,
) -> dict:
    """Compare observed telemetry from two deployed versions."""
    if not 1 <= days <= 365:
        raise ValueError("days must be between 1 and 365")

    for version in (version_a, version_b):
        if not VERSION_PATTERN.fullmatch(version):
            raise ValueError("Invalid model version")

    if version_a == version_b:
        raise ValueError("Select two different model versions")

    cutoff = datetime.now(UTC) - timedelta(days=days)

    engine = create_engine(
        database_url,
        pool_pre_ping=True,
        pool_recycle=300,
    )

    try:
        with Session(engine) as session:
            first = aggregate_version(session, version_a, cutoff)
            second = aggregate_version(session, version_b, cutoff)

        metrics = (
            "mean_latency_ms",
            "p95_latency_ms",
            "mean_probability",
            "predicted_churn_rate",
        )

        differences = {}

        for metric in metrics:
            a = first[metric]
            b = second[metric]

            differences[metric] = b - a if a is not None and b is not None else None

        return {
            "window_days": days,
            "source": "persistent_database",
            "version_a": first,
            "version_b": second,
            "difference_b_minus_a": differences,
            "comparable_population": False,
            "ground_truth_available": False,
        }

    finally:
        engine.dispose()


@router.get("/compare")
def monitoring_compare(
    version_a: str,
    version_b: str,
    days: int = 30,
    x_monitoring_token: str | None = Header(default=None),
):
    """Return authenticated model-version telemetry comparison."""
    expected = os.getenv("MLFORGE_MONITORING_TOKEN")

    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Monitoring authentication unavailable",
        )

    if not x_monitoring_token or not secrets.compare_digest(
        x_monitoring_token, expected
    ):
        raise HTTPException(
            status_code=403,
            detail="Forbidden",
        )

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise HTTPException(
            status_code=503,
            detail="Persistent telemetry unavailable",
        )

    if database_url.startswith("postgresql://"):
        database_url = database_url.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1,
        )

    try:
        return compare_models(
            database_url,
            version_a=version_a,
            version_b=version_b,
            days=days,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Model comparison unavailable",
        ) from exc
