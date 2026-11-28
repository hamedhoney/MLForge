from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from mlforge.api.main import deployment_events, deployment_history


class FakeStore:
    """In-memory replacement for deployment audit storage."""

    def history(self, limit=50):
        return [
            {
                "github_run_id": 123,
                "status": "verified",
            }
        ]

    def events(self, run_id):
        return [{"status": "approved"}] if run_id == 123 else []


@pytest.fixture
def mock_request():
    """Create a mock FastAPI request with audit storage."""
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

    assert result["deployments"][0]["status"] == "verified"
    assert result["deployments"][0]["github_run_id"] == 123


def test_events_not_found(monkeypatch, mock_request):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "secret")

    with pytest.raises(HTTPException) as exc:
        deployment_events(
            999,
            mock_request,
            x_monitoring_token="secret",
        )

    assert exc.value.status_code == 404


def test_events_return_successfully(monkeypatch, mock_request):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "secret")

    result = deployment_events(
        123,
        mock_request,
        x_monitoring_token="secret",
    )

    assert result["github_run_id"] == 123
    assert result["events"] == [{"status": "approved"}]


def test_history_rejects_invalid_limit(monkeypatch, mock_request):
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
