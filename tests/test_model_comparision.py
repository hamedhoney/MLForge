from datetime import UTC, datetime, timedelta

import pytest
from fastapi import HTTPException
from sqlalchemy.orm import Session

from mlforge.monitoring.comparison import (
    aggregate_version,
    compare_models,
    monitoring_compare,
    percentile,
)
from mlforge.monitoring.storage import (
    Base,
    InferenceRecord,
)


@pytest.fixture
def database_url(tmp_path):
    """Create an isolated SQLite telemetry database."""
    return f"sqlite:///{tmp_path / 'comparison.db'}"


@pytest.fixture
def populated_database(database_url):
    """Populate deterministic telemetry for two model versions."""
    from sqlalchemy import create_engine

    engine = create_engine(database_url)

    Base.metadata.create_all(engine)

    now = datetime.now(UTC)

    records = [
        InferenceRecord(
            timestamp=now - timedelta(hours=1),
            model_version="v0.3.1",
            latency_ms=10.0,
            probability=0.2,
            prediction=0,
        ),
        InferenceRecord(
            timestamp=now - timedelta(hours=2),
            model_version="v0.3.1",
            latency_ms=20.0,
            probability=0.4,
            prediction=1,
        ),
        InferenceRecord(
            timestamp=now - timedelta(hours=1),
            model_version="v0.4.4",
            latency_ms=5.0,
            probability=0.1,
            prediction=0,
        ),
        InferenceRecord(
            timestamp=now - timedelta(hours=2),
            model_version="v0.4.4",
            latency_ms=15.0,
            probability=0.3,
            prediction=0,
        ),
    ]

    with Session(engine) as session:
        session.add_all(records)
        session.commit()

    engine.dispose()

    return database_url


def test_percentile_empty():
    assert percentile([], 0.95) is None


def test_percentile_single_value():
    assert percentile([10.0], 0.95) == 10.0


def test_percentile_interpolation():
    assert percentile([10.0, 20.0], 0.95) == pytest.approx(
        19.5
    )


def test_aggregate_version(populated_database):
    from sqlalchemy import create_engine

    engine = create_engine(populated_database)

    try:
        with Session(engine) as session:
            result = aggregate_version(
                session,
                "v0.3.1",
                datetime.now(UTC) - timedelta(days=7),
            )

        assert result["predictions"] == 2
        assert result["mean_latency_ms"] == pytest.approx(15.0)
        assert result["p95_latency_ms"] == pytest.approx(19.5)
        assert result["mean_probability"] == pytest.approx(0.3)
        assert result["predicted_churn_rate"] == pytest.approx(0.5)

    finally:
        engine.dispose()


def test_compare_models(populated_database):
    result = compare_models(
        populated_database,
        version_a="v0.3.1",
        version_b="v0.4.4",
        days=7,
    )

    assert result["source"] == "persistent_database"
    assert result["version_a"]["predictions"] == 2
    assert result["version_b"]["predictions"] == 2

    assert result["difference_b_minus_a"][
        "mean_latency_ms"
    ] == pytest.approx(-5.0)

    assert result["difference_b_minus_a"][
        "mean_probability"
    ] == pytest.approx(-0.1)

    assert result["ground_truth_available"] is False
    assert result["comparable_population"] is False


def test_missing_version_returns_empty_metrics(populated_database):
    result = compare_models(
        populated_database,
        version_a="v0.3.1",
        version_b="v9.9.9",
        days=7,
    )

    assert result["version_b"]["predictions"] == 0
    assert result["version_b"]["mean_latency_ms"] is None
    assert result["version_b"]["p95_latency_ms"] is None

    assert result["difference_b_minus_a"][
        "mean_latency_ms"
    ] is None


@pytest.mark.parametrize(
    ("version_a", "version_b", "days"),
    [
        ("invalid", "v0.4.4", 30),
        ("v0.3.1", "invalid", 30),
        ("v0.4.4", "v0.4.4", 30),
        ("v0.3.1", "v0.4.4", 0),
        ("v0.3.1", "v0.4.4", 366),
    ],
)
def test_invalid_comparison(
    populated_database,
    version_a,
    version_b,
    days,
):
    with pytest.raises(ValueError):
        compare_models(
            populated_database,
            version_a=version_a,
            version_b=version_b,
            days=days,
        )


def test_comparison_requires_authentication(monkeypatch):
    monkeypatch.setenv(
        "MLFORGE_MONITORING_TOKEN",
        "test-secret",
    )

    with pytest.raises(HTTPException) as exc:
        monitoring_compare(
            version_a="v0.3.1",
            version_b="v0.4.4",
            x_monitoring_token="wrong",
        )

    assert exc.value.status_code == 403


def test_comparison_requires_database(monkeypatch):
    monkeypatch.setenv(
        "MLFORGE_MONITORING_TOKEN",
        "test-secret",
    )
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(HTTPException) as exc:
        monitoring_compare(
            version_a="v0.3.1",
            version_b="v0.4.4",
            x_monitoring_token="test-secret",
        )

    assert exc.value.status_code == 503


def test_comparison_endpoint(monkeypatch, populated_database):
    monkeypatch.setenv(
        "MLFORGE_MONITORING_TOKEN",
        "test-secret",
    )
    monkeypatch.setenv(
        "DATABASE_URL",
        populated_database,
    )

    result = monitoring_compare(
        version_a="v0.3.1",
        version_b="v0.4.4",
        days=7,
        x_monitoring_token="test-secret",
    )

    assert result["version_a"]["predictions"] == 2
    assert result["version_b"]["predictions"] == 2
