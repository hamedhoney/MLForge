import logging
import os
import secrets
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Query
from sqlalchemy import create_engine, text

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/monitoring", tags=["monitoring"])


def _authenticate(token: str | None) -> None:
    expected = os.getenv("MLFORGE_MONITORING_TOKEN")

    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Monitoring authentication unavailable",
        )

    if not token or not secrets.compare_digest(token, expected):
        raise HTTPException(status_code=403, detail="Forbidden")


def _database_url() -> str:
    url = os.getenv("DATABASE_URL", "")

    if not url:
        raise HTTPException(
            status_code=503,
            detail="Persistent monitoring unavailable",
        )

    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg://", 1)

    return url


def _iso(value):
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat()
    return value


def _query(statement: str, parameters: dict) -> list[dict]:
    engine = create_engine(
        _database_url(),
        pool_pre_ping=True,
        pool_recycle=300,
    )

    try:
        with engine.connect() as connection:
            rows = connection.execute(text(statement), parameters).mappings().all()

        return [{key: _iso(value) for key, value in dict(row).items()} for row in rows]
    except Exception as exc:
        logger.exception("Monitoring alert database query failed")
        raise HTTPException(
            status_code=503,
            detail="Monitoring alert history unavailable",
        ) from exc
    finally:
        engine.dispose()


@router.get("/evaluations")
def list_evaluations(
    x_monitoring_token: Annotated[str | None, Header()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    model_version: str | None = None,
):
    """Return monitoring evaluations with their alert counts."""
    _authenticate(x_monitoring_token)

    if model_version is not None and (not model_version or len(model_version) > 64):
        raise HTTPException(
            status_code=422,
            detail="Invalid model version",
        )

    rows = _query(
        """
        SELECT
            e.id,
            e.github_run_id,
            e.model_version,
            e.evaluated_at,
            e.observation_window_hours,
            e.sample_count,
            e.status,
            e.evaluated_rules,
            e.skipped_rules,
            e.created_at,
            COUNT(a.id) AS alert_count,
            COUNT(a.id) FILTER (
                WHERE a.severity = 'critical'
            ) AS critical_count,
            COUNT(a.id) FILTER (
                WHERE a.severity = 'warning'
            ) AS warning_count
        FROM public.monitoring_evaluations e
        LEFT JOIN public.monitoring_alerts a
            ON a.evaluation_id = e.id
        WHERE (
            CAST(:version AS VARCHAR) IS NULL
            OR e.model_version = :version
        )
        GROUP BY e.id
        ORDER BY e.evaluated_at DESC, e.id DESC
        LIMIT :limit
        """,
        {"version": model_version, "limit": limit},
    )

    return {
        "source": "persistent_database",
        "evaluations": rows,
    }


@router.get("/alerts")
def list_alerts(
    x_monitoring_token: Annotated[str | None, Header()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
):
    """Return recent triggered monitoring alerts."""
    _authenticate(x_monitoring_token)

    rows = _query(
        """
        SELECT
            a.id,
            a.evaluation_id,
            e.github_run_id,
            a.rule_id,
            a.severity,
            a.model_version,
            a.metric,
            a.observed_value,
            a.threshold,
            a.message,
            a.triggered_at
        FROM public.monitoring_alerts a
        JOIN public.monitoring_evaluations e
            ON e.id = a.evaluation_id
        ORDER BY a.triggered_at DESC, a.id DESC
        LIMIT :limit
        """,
        {"limit": limit},
    )

    return {
        "source": "persistent_database",
        "alerts": rows,
    }
