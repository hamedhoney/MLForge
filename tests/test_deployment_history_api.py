from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from mlforge.api.main import deployment_events, deployment_history


class FakeStore:
    """In-memory deployment history reader."""

    def __init__(self):
        self.deployments = [
            {
                "github_run_id": 123,
                "model_version": "v0.4.4",
                "status": "verified",
                "record_source": "historical_backfill",
            },
            {
                "github_run_id": 456,
                "model_version": "v0.4.5",
                "status": "verified",
                "record_source": "live",
            },
        ]

    def exists(self, github_run_id):
        return any(row["github_run_id"] == github_run_id for row in self.deployments)

    def history(self, limit=50):
        return self.deployments[:limit]

    def events(self, github_run_id):
        if github_run_id == 456:
            return [
                {"status": "approved"},
                {"status": "deploying"},
                {"status": "verified"},
            ]

        return []


@pytest.fixture
def mock_request():
    """Provide an isolated mock request."""
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(deployment_audit_store=FakeStore()))
    )


def test_history_authentication(monkeypatch, mock_request):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "secret")

    with pytest.raises(HTTPException) as exc:
        deployment_history(
            mock_request,
            x_monitoring_token="wrong",
        )

    assert exc.value.status_code == 403


def test_history_returns_audits(monkeypatch, mock_request):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "secret")

    result = deployment_history(
        mock_request,
        x_monitoring_token="secret",
    )

    assert result["source"] == "persistent_database"
    assert len(result["deployments"]) == 2
    assert result["deployments"][0]["record_source"] == "historical_backfill"


def test_historical_deployment_returns_empty_events(
    monkeypatch,
    mock_request,
):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "secret")

    result = deployment_events(
        123,
        mock_request,
        x_monitoring_token="secret",
    )

    assert result == {
        "github_run_id": 123,
        "events": [],
    }


def test_live_deployment_returns_events(
    monkeypatch,
    mock_request,
):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "secret")

    result = deployment_events(
        456,
        mock_request,
        x_monitoring_token="secret",
    )

    assert [event["status"] for event in result["events"]] == [
        "approved",
        "deploying",
        "verified",
    ]


def test_unknown_deployment_returns_404(
    monkeypatch,
    mock_request,
):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "secret")

    with pytest.raises(HTTPException) as exc:
        deployment_events(
            999,
            mock_request,
            x_monitoring_token="secret",
        )

    assert exc.value.status_code == 404


def test_invalid_run_id_returns_422(
    monkeypatch,
    mock_request,
):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "secret")

    with pytest.raises(HTTPException) as exc:
        deployment_events(
            0,
            mock_request,
            x_monitoring_token="secret",
        )

    assert exc.value.status_code == 422


def test_invalid_history_limit(monkeypatch, mock_request):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "secret")

    with pytest.raises(HTTPException) as exc:
        deployment_history(
            mock_request,
            x_monitoring_token="secret",
            limit=101,
        )

    assert exc.value.status_code == 422


def test_history_unavailable_without_storage(
    monkeypatch,
    mock_request,
):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "secret")
    mock_request.app.state.deployment_audit_store = None

    with pytest.raises(HTTPException) as exc:
        deployment_history(
            mock_request,
            x_monitoring_token="secret",
        )

    assert exc.value.status_code == 503


def test_events_unavailable_without_storage(
    monkeypatch,
    mock_request,
):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "secret")
    mock_request.app.state.deployment_audit_store = None

    with pytest.raises(HTTPException) as exc:
        deployment_events(
            123,
            mock_request,
            x_monitoring_token="secret",
        )

    assert exc.value.status_code == 503
