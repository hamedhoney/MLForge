"""Focused API endpoint tests with isolated fake audit storage."""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from mlforge.api.main import deployment_events, deployment_history


class FakeStore:
    def history(self, limit=50):
        return [{"github_run_id": 123, "status": "verified"}]

    def events(self, run_id):
        return [{"status": "approved"}] if run_id == 123 else []


@pytest.fixture
def request():
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(deployment_audit_store=FakeStore()))
    )


def test_history_authentication(monkeypatch, request):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "secret")
    with pytest.raises(HTTPException) as exc:
        deployment_history(request, x_monitoring_token="wrong")
    assert exc.value.status_code == 403


def test_history_returns_audits(monkeypatch, request):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "secret")
    result = deployment_history(request, x_monitoring_token="secret")
    assert result["deployments"][0]["status"] == "verified"


def test_events_not_found(monkeypatch, request):
    monkeypatch.setenv("MLFORGE_MONITORING_TOKEN", "secret")
    with pytest.raises(HTTPException) as exc:
        deployment_events(999, request, x_monitoring_token="secret")
    assert exc.value.status_code == 404
