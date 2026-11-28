from datetime import UTC, datetime, timedelta

import pytest

from mlforge.monitoring.scheduled_check import (
    build_snapshot,
    run_monitoring,
)


def yesterday():
    return (datetime.now(UTC) - timedelta(days=1)).date().isoformat()


def test_build_snapshot():
    result = build_snapshot(
        model_version="v0.4.4",
        summary={"source": "persistent_database"},
        history={
            "points": [
                {
                    "date": yesterday(),
                    "predictions": 50,
                    "mean_latency_ms": 25.0,
                    "p95_latency_ms": 40.0,
                }
            ]
        },
        window_hours=24,
    )

    assert result.model_version == "v0.4.4"
    assert result.prediction_count == 50
    assert result.mean_latency_ms == 25.0
    assert result.p95_latency_ms == 40.0


def test_missing_day_returns_zero():
    result = build_snapshot(
        model_version="v0.4.4",
        summary={"source": "persistent_database"},
        history={"points": []},
        window_hours=24,
    )

    assert result.prediction_count == 0
    assert result.mean_latency_ms is None


def test_reject_process_memory():
    with pytest.raises(ValueError):
        build_snapshot(
            model_version="v0.4.4",
            summary={"source": "process_memory"},
            history={"points": []},
            window_hours=24,
        )


def test_invalid_version():
    with pytest.raises(ValueError):
        build_snapshot(
            model_version="invalid",
            summary={"source": "persistent_database"},
            history={"points": []},
            window_hours=24,
        )


def test_run_monitoring(monkeypatch):
    def fake_request(base_url, path, *, token=None):
        if path == "/model/info":
            return {"model_version": "v0.4.4"}

        if path.startswith("/monitoring/summary"):
            return {"source": "persistent_database"}

        return {
            "points": [
                {
                    "date": yesterday(),
                    "predictions": 50,
                    "mean_latency_ms": 25.0,
                    "p95_latency_ms": 40.0,
                }
            ]
        }

    monkeypatch.setattr(
        "mlforge.monitoring.scheduled_check.request_json",
        fake_request,
    )

    report = run_monitoring(
        api_url="https://example.com",
        token="test-token",
    )

    assert report["model_version"] == "v0.4.4"
    assert report["sample_count"] == 50
    assert report["monitoring_mode"] == "daily_utc"
    assert report["alert_count"] == 0
    assert "error_rate" in report["skipped_rules"]
    assert "inference_volume" in report["skipped_rules"]
    assert "prediction_drift" in report["skipped_rules"]
