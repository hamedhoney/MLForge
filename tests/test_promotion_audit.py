import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from mlforge.registry.deployment_audit import DeploymentAuditStore
from mlforge.registry.promotion_audit import (
    PromotionIdentity,
    get_approved_reviewer,
    read_release_identity,
    record_audit,
    start_audit,
)


@pytest.fixture
def store(tmp_path: Path):
    audit = DeploymentAuditStore(f"sqlite:///{tmp_path / 'audit.db'}")
    audit.initialize()
    yield audit
    audit.close()


@pytest.fixture
def identity():
    return PromotionIdentity(
        run_id=12345,
        version="v0.4.5",
        previous_version="v0.4.4",
        training_commit="a" * 40,
        quality_run_id=67890,
        approved_by="reviewer",
    )


def test_start_audit(store, identity):
    audit_id = start_audit(store, identity)

    assert audit_id > 0
    assert store.history()[0]["status"] == "approved"
    assert store.history()[0]["approved_by"] == "reviewer"


def test_start_audit_is_idempotent(store, identity):
    first = start_audit(store, identity)
    second = start_audit(store, identity)

    assert first == second
    assert len(store.events(identity.run_id)) == 1


def test_record_deployment(store, identity):
    start_audit(store, identity)

    record_audit(
        store,
        run_id=identity.run_id,
        status="deploying",
        deployment_id="dep-123",
    )

    record_audit(
        store,
        run_id=identity.run_id,
        status="verified",
        deployment_id="dep-123",
    )

    assert [event["status"] for event in store.events(identity.run_id)] == [
        "approved",
        "deploying",
        "verified",
    ]


def test_record_failure_and_rollback(store, identity):
    start_audit(store, identity)

    record_audit(
        store,
        run_id=identity.run_id,
        status="failed",
    )
    record_audit(
        store,
        run_id=identity.run_id,
        status="rollback_started",
    )
    record_audit(
        store,
        run_id=identity.run_id,
        status="rolled_back",
        deployment_id="dep-rollback",
    )

    assert store.history()[0]["status"] == "rolled_back"


def test_invalid_transition_is_rejected(store, identity):
    start_audit(store, identity)

    with pytest.raises(ValueError, match="Invalid transition"):
        record_audit(
            store,
            run_id=identity.run_id,
            status="verified",
        )


def test_read_release_identity(tmp_path):
    manifest = {
        "release_version": "v0.4.5",
        "training_git_commit": "a" * 40,
        "quality_gate_run_id": "67890",
        "promotion": {
            "champion_version": "v0.4.4",
        },
    }

    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = read_release_identity(
        path,
        run_id=12345,
        approved_by="reviewer",
    )

    assert result.version == "v0.4.5"
    assert result.previous_version == "v0.4.4"
    assert result.quality_run_id == 67890


def test_get_verified_production_reviewer():
    approvals = [
        {
            "state": "approved",
            "environments": [{"name": "production"}],
            "user": {"login": "reviewer"},
        }
    ]

    response = MagicMock()
    response.read.return_value = json.dumps(approvals).encode()

    context = MagicMock()
    context.__enter__.return_value = response

    with patch(
        "mlforge.registry.promotion_audit.urlopen",
        return_value=context,
    ):
        reviewer = get_approved_reviewer(
            repository="owner/repo",
            run_id=12345,
            token="test-token",
        )

    assert reviewer == "reviewer"


def test_reject_missing_production_approval():
    response = MagicMock()
    response.read.return_value = b"[]"

    context = MagicMock()
    context.__enter__.return_value = response

    with patch(
        "mlforge.registry.promotion_audit.urlopen",
        return_value=context,
    ):
        with pytest.raises(RuntimeError, match="No verified"):
            get_approved_reviewer(
                repository="owner/repo",
                run_id=12345,
                token="test-token",
            )
