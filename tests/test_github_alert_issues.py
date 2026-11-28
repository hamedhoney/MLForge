import pytest

from mlforge.monitoring import github_alert_issues as issues


def report(severity="critical"):
    return {
        "model_version": "v0.4.4",
        "alert_count": 1,
        "skipped_rules": [],
        "alerts": [
            {
                "rule_id": "mean_latency",
                "severity": severity,
                "model_version": "v0.4.4",
                "metric": "mean_latency_ms",
                "observed_value": 1200.0,
                "threshold": 1000.0,
                "message": "Latency threshold exceeded",
                "timestamp": "2026-11-28T00:00:00+00:00",
            }
        ],
    }


def test_critical_alert_selected():
    result = issues.validate_report(report())

    assert len(result) == 1
    assert result[0]["rule_id"] == "mean_latency"


def test_warning_ignored():
    assert issues.validate_report(report("warning")) == []


def test_duplicate_rule_rejected():
    payload = report()
    payload["alerts"].append(payload["alerts"][0])
    payload["alert_count"] = 2

    with pytest.raises(ValueError):
        issues.validate_report(payload)


def test_skipped_rule_cannot_alert():
    payload = report()
    payload["skipped_rules"] = ["mean_latency"]

    with pytest.raises(ValueError):
        issues.validate_report(payload)


def test_create_issue(monkeypatch):
    calls = []

    def fake_request(method, path, payload=None):
        calls.append((method, path, payload))

        if method == "GET":
            return []

        return {"html_url": "https://github.com/test/repo/issues/1"}

    monkeypatch.setattr(
        issues,
        "github_request",
        fake_request,
    )

    result = issues.process_alerts(
        report=report(),
        repository="test/repo",
        run_id=123,
    )

    assert result["created"] == 1
    assert result["updated"] == 0
    assert any(call[0] == "POST" for call in calls)


def test_update_existing_issue(monkeypatch):
    def fake_request(method, path, payload=None):
        if method == "GET":
            return [
                {
                    "number": 7,
                    "state": "open",
                    "body": issues.issue_marker("v0.4.4", "mean_latency"),
                    "html_url": ("https://github.com/test/repo/issues/7"),
                }
            ]

        return {"html_url": ("https://github.com/test/repo/issues/7")}

    monkeypatch.setattr(
        issues,
        "github_request",
        fake_request,
    )

    result = issues.process_alerts(
        report=report(),
        repository="test/repo",
        run_id=123,
    )

    assert result["created"] == 0
    assert result["updated"] == 1


def test_no_critical_alerts(monkeypatch):
    def fail_request(*args, **kwargs):
        raise AssertionError("GitHub API should not be called")

    monkeypatch.setattr(
        issues,
        "github_request",
        fail_request,
    )

    result = issues.process_alerts(
        report=report("warning"),
        repository="test/repo",
        run_id=123,
    )

    assert result["critical_alerts"] == 0
    assert result["created"] == 0
