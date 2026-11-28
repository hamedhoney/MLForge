import pytest
from fastapi import HTTPException

from mlforge.monitoring import alerts_api


def test_missing_authentication(monkeypatch):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "test-secret")

    with pytest.raises(HTTPException) as exc:
        alerts_api.list_evaluations(
            x_monitoring_token="invalid",
            limit=50,
        )

    assert exc.value.status_code == 403


def test_missing_configuration(monkeypatch):
    monkeypatch.delenv(
        "MLFORGE_MONITORING_TOKEN",
        raising=False,
    )

    with pytest.raises(HTTPException) as exc:
        alerts_api.list_alerts(
            x_monitoring_token="test",
            limit=50,
        )

    assert exc.value.status_code == 503


def test_evaluations_response(monkeypatch):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "test-secret")

    monkeypatch.setattr(
        alerts_api,
        "_query",
        lambda statement, params: [
            {
                "id": 1,
                "model_version": "v0.4.4",
                "status": "insufficient_data",
                "sample_count": 0,
            }
        ],
    )

    result = alerts_api.list_evaluations(
        x_monitoring_token="test-secret",
        limit=50,
    )

    assert result["source"] == "persistent_database"
    assert len(result["evaluations"]) == 1
    assert result["evaluations"][0]["status"] == "insufficient_data"


def test_alerts_response(monkeypatch):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "test-secret")

    monkeypatch.setattr(
        alerts_api,
        "_query",
        lambda statement, params: [
            {
                "rule_id": "mean_latency",
                "severity": "warning",
            }
        ],
    )

    result = alerts_api.list_alerts(
        x_monitoring_token="test-secret",
        limit=50,
    )

    assert result["alerts"][0]["severity"] == "warning"


def test_invalid_model_version(monkeypatch):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "test-secret")

    with pytest.raises(HTTPException) as exc:
        alerts_api.list_evaluations(
            x_monitoring_token="test-secret",
            model_version="",
        )

    assert exc.value.status_code == 422
