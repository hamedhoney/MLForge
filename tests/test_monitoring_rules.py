import pytest

from mlforge.monitoring.alert_schemas import Severity
from mlforge.monitoring.rules import (
    MonitoringSnapshot,
    MonitoringThresholds,
    evaluate_rules,
)


def snapshot(**overrides):
    values = {
        "model_version": "v0.4.4",
        "observation_window_hours": 6,
        "prediction_count": 200,
        "mean_latency_ms": 100.0,
        "p95_latency_ms": 200.0,
        "request_count": 200,
        "error_count": 0,
        "expected_prediction_count": 200,
        "population_stability_index": 0.01,
        "drift_sample_count": 200,
    }
    values.update(overrides)
    return MonitoringSnapshot(**values)


def test_healthy_snapshot():
    result = evaluate_rules(snapshot())

    assert result.passed
    assert result.alert_count if hasattr(result, "alert_count") else True
    assert len(result.alerts) == 0


def test_mean_latency_warning():
    result = evaluate_rules(snapshot(mean_latency_ms=700.0))

    assert len(result.alerts) == 1
    assert result.alerts[0].rule_id == "mean_latency"
    assert result.alerts[0].severity == Severity.WARNING


def test_mean_latency_critical():
    result = evaluate_rules(snapshot(mean_latency_ms=1200.0))

    assert result.alerts[0].severity == Severity.CRITICAL


def test_p95_latency_critical():
    result = evaluate_rules(snapshot(p95_latency_ms=2500.0))

    assert any(
        alert.rule_id == "p95_latency" and alert.severity == Severity.CRITICAL
        for alert in result.alerts
    )


def test_error_rate_warning():
    result = evaluate_rules(
        snapshot(
            request_count=200,
            error_count=6,
        )
    )

    assert any(
        alert.rule_id == "error_rate" and alert.severity == Severity.WARNING
        for alert in result.alerts
    )


def test_error_rate_critical():
    result = evaluate_rules(
        snapshot(
            request_count=200,
            error_count=20,
        )
    )

    assert any(
        alert.rule_id == "error_rate" and alert.severity == Severity.CRITICAL
        for alert in result.alerts
    )


def test_volume_warning():
    result = evaluate_rules(
        snapshot(
            prediction_count=80,
            expected_prediction_count=200,
        )
    )

    assert any(
        alert.rule_id == "inference_volume" and alert.severity == Severity.WARNING
        for alert in result.alerts
    )


def test_volume_critical():
    result = evaluate_rules(
        snapshot(
            prediction_count=20,
            expected_prediction_count=200,
        )
    )

    assert any(
        alert.rule_id == "inference_volume" and alert.severity == Severity.CRITICAL
        for alert in result.alerts
    )


def test_prediction_drift_warning():
    result = evaluate_rules(
        snapshot(
            population_stability_index=0.15,
        )
    )

    assert any(
        alert.rule_id == "prediction_drift" and alert.severity == Severity.WARNING
        for alert in result.alerts
    )


def test_prediction_drift_critical():
    result = evaluate_rules(
        snapshot(
            population_stability_index=0.30,
        )
    )

    assert any(
        alert.rule_id == "prediction_drift" and alert.severity == Severity.CRITICAL
        for alert in result.alerts
    )


def test_insufficient_samples_skip_latency():
    result = evaluate_rules(snapshot(prediction_count=5))

    assert "mean_latency" in result.skipped_rules
    assert "p95_latency" in result.skipped_rules


def test_insufficient_samples_skip_drift():
    result = evaluate_rules(snapshot(drift_sample_count=10))

    assert "prediction_drift" in result.skipped_rules


def test_missing_request_counts_skip_error_rate():
    result = evaluate_rules(
        snapshot(
            request_count=None,
            error_count=None,
        )
    )

    assert "error_rate" in result.skipped_rules


def test_missing_volume_baseline():
    result = evaluate_rules(snapshot(expected_prediction_count=None))

    assert "inference_volume" in result.skipped_rules


def test_invalid_error_count():
    with pytest.raises(ValueError):
        evaluate_rules(
            snapshot(
                request_count=100,
                error_count=200,
            )
        )


def test_invalid_latency():
    with pytest.raises(ValueError):
        evaluate_rules(snapshot(mean_latency_ms=-1.0))


def test_serialization():
    result = evaluate_rules(snapshot(mean_latency_ms=700.0))

    payload = result.to_dict()

    assert payload["model_version"] == "v0.4.4"
    assert payload["alert_count"] == 1
    assert payload["alerts"][0]["severity"] == "warning"


def test_custom_thresholds():
    config = MonitoringThresholds(
        mean_latency_warning_ms=100.0,
        mean_latency_critical_ms=200.0,
    )

    result = evaluate_rules(
        snapshot(mean_latency_ms=150.0),
        thresholds=config,
    )

    assert any(
        alert.rule_id == "mean_latency" and alert.severity == Severity.WARNING
        for alert in result.alerts
    )
