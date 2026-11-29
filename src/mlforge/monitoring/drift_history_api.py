import logging
import os
import secrets
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Query
from sqlalchemy import create_engine, text

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/monitoring/drift", tags=["drift"])


def authenticate(token: str | None) -> None:
    expected = os.getenv("MLFORGE_MONITORING_TOKEN")
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Monitoring authentication unavailable",
        )
    if not token or not secrets.compare_digest(token, expected):
        raise HTTPException(status_code=403, detail="Forbidden")


def database_url() -> str:
    url = os.getenv("DATABASE_URL", "")
    if not url:
        raise HTTPException(
            status_code=503,
            detail="Persistent drift history unavailable",
        )
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url


def serialize(row) -> dict:
    result = dict(row)
    for key, value in result.items():
        if isinstance(value, datetime):
            result[key] = value.astimezone(UTC).isoformat()
        elif hasattr(value, "isoformat"):
            result[key] = value.isoformat()
    return result


def query_rows(statement: str, params: dict) -> list[dict]:
    engine = create_engine(
        database_url(),
        pool_pre_ping=True,
        pool_recycle=300,
    )
    try:
        with engine.connect() as connection:
            rows = connection.execute(text(statement), params).mappings().all()
        return [serialize(row) for row in rows]
    except Exception as exc:
        logger.exception("Drift history query failed")
        raise HTTPException(
            status_code=503,
            detail="Drift history unavailable",
        ) from exc
    finally:
        engine.dispose()


@router.get("/history")
def drift_history(
    x_monitoring_token: Annotated[str | None, Header()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
    model_version: str | None = None,
):
    """Return recent drift evaluations and coverage."""
    authenticate(x_monitoring_token)

    if model_version is not None and (not model_version or len(model_version) > 64):
        raise HTTPException(422, "Invalid model version")

    rows = query_rows(
        """
        SELECT
            id,
            github_run_id,
            model_version,
            reference_id,
            dataset_sha256,
            window_start,
            window_end_exclusive,
            evaluated_at,
            reference_sample_count,
            production_sample_count,
            overall_status,
            critical_count,
            warning_count,
            insufficient_data_count,
            created_at
        FROM public.feature_drift_evaluations
        WHERE (
            :version IS NULL
            OR model_version = :version
        )
        ORDER BY evaluated_at DESC, id DESC
        LIMIT :limit
        """,
        {"version": model_version, "limit": limit},
    )

    return {
        "source": "persistent_database",
        "evaluations": rows,
    }


@router.get("/evaluations/{evaluation_id}")
def drift_evaluation(
    evaluation_id: int,
    x_monitoring_token: Annotated[str | None, Header()] = None,
):
    """Return one evaluation and its per-feature drift scores."""
    authenticate(x_monitoring_token)

    if evaluation_id <= 0:
        raise HTTPException(422, "Invalid evaluation ID")

    evaluations = query_rows(
        """
        SELECT
            id,
            github_run_id,
            model_version,
            reference_id,
            dataset_sha256,
            window_start,
            window_end_exclusive,
            evaluated_at,
            reference_sample_count,
            production_sample_count,
            overall_status,
            critical_count,
            warning_count,
            insufficient_data_count
        FROM public.feature_drift_evaluations
        WHERE id = :evaluation_id
        """,
        {"evaluation_id": evaluation_id},
    )

    if not evaluations:
        raise HTTPException(404, "Drift evaluation not found")

    features = query_rows(
        """
        SELECT
            feature_name,
            method,
            status,
            score,
            reference_count,
            current_count,
            warning_threshold,
            critical_threshold
        FROM public.feature_drift_results
        WHERE evaluation_id = :evaluation_id
        ORDER BY feature_name
        """,
        {"evaluation_id": evaluation_id},
    )

    return {
        "source": "persistent_database",
        "evaluation": evaluations[0],
        "features": features,
    }
