import math
from dataclasses import dataclass

from mlforge.monitoring.alert_schemas import (
    MonitoringAlert,
    MonitoringResult,
    Severity,
    utc_timestamp,
)


@dataclass(frozen=True, slots=True)
class MonitoringThresholds:
    """Configurable monitoring thresholds."""

    mean_latency_warning_ms: float = 500.0
    mean_latency_critical_ms: float = 1000.0

    p95_latency_warning_ms: float = 1000.0
    p95_latency_critical_ms: float = 2000.0

    error_rate_warning: float = 0.02
    error_rate_critical: float = 0.05

    volume_warning_ratio: float = 0.50
    volume_critical_ratio: float = 0.20

    psi_warning: float = 0.10
    psi_critical: float = 0.25

    min_latency_samples: int = 30
    min_error_requests: int = 100
    min_volume_baseline: int = 100
    min_drift_samples: int = 100


@dataclass(frozen=True, slots=True)
class MonitoringSnapshot:
    """Aggregated production monitoring observations."""

    model_version: str
    observation_window_hours: int
    prediction_count: int

    mean_latency_ms: float | None = None
    p95_latency_ms: float | None = None

    request_count: int | None = None
    error_count: int | None = None

    expected_prediction_count: float | None = None

    population_stability_index: float | None = None
    drift_sample_count: int | None = None


def _validate_nonnegative(
    value: float | int | None,
    name: str,
) -> None:
    if value is None:
        return

    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {name}")


def validate_snapshot(snapshot: MonitoringSnapshot) -> None:
    """Reject invalid monitoring observations."""
    if not snapshot.model_version:
        raise ValueError("Missing model version")

    if snapshot.observation_window_hours <= 0:
        raise ValueError("Invalid observation window")

    for name in (
        "prediction_count",
        "mean_latency_ms",
        "p95_latency_ms",
        "request_count",
        "error_count",
        "expected_prediction_count",
        "population_stability_index",
        "drift_sample_count",
    ):
        _validate_nonnegative(
            getattr(snapshot, name),
            name,
        )

    if (
        snapshot.request_count is not None
        and snapshot.error_count is not None
        and snapshot.error_count > snapshot.request_count
    ):
        raise ValueError("Error count exceeds request count")


def evaluate_rules(
    snapshot: MonitoringSnapshot,
    thresholds: MonitoringThresholds | None = None,
) -> MonitoringResult:
    """Evaluate monitoring rules without external side effects."""
    validate_snapshot(snapshot)

    config = thresholds or MonitoringThresholds()
    timestamp = utc_timestamp()

    alerts: list[MonitoringAlert] = []
    skipped: list[str] = []

    def add_alert(
        *,
        rule_id: str,
        severity: Severity,
        metric: str,
        value: float,
        threshold: float,
        message: str,
    ) -> None:
        alerts.append(
            MonitoringAlert(
                rule_id=rule_id,
                severity=severity,
                model_version=snapshot.model_version,
                metric=metric,
                observed_value=value,
                threshold=threshold,
                message=message,
                timestamp=timestamp,
            )
        )

    def evaluate_upper(
        *,
        rule_id: str,
        metric: str,
        value: float | None,
        warning: float,
        critical: float,
        eligible: bool,
    ) -> None:
        if not eligible or value is None:
            skipped.append(rule_id)
            return

        if value > critical:
            severity = Severity.CRITICAL
            threshold = critical
        elif value > warning:
            severity = Severity.WARNING
            threshold = warning
        else:
            return

        add_alert(
            rule_id=rule_id,
            severity=severity,
            metric=metric,
            value=value,
            threshold=threshold,
            message=(f"{metric} exceeded the {severity.value} threshold"),
        )

    enough_latency = snapshot.prediction_count >= config.min_latency_samples

    evaluate_upper(
        rule_id="mean_latency",
        metric="mean_latency_ms",
        value=snapshot.mean_latency_ms,
        warning=config.mean_latency_warning_ms,
        critical=config.mean_latency_critical_ms,
        eligible=enough_latency,
    )

    evaluate_upper(
        rule_id="p95_latency",
        metric="p95_latency_ms",
        value=snapshot.p95_latency_ms,
        warning=config.p95_latency_warning_ms,
        critical=config.p95_latency_critical_ms,
        eligible=enough_latency,
    )

    if (
        snapshot.request_count is None
        or snapshot.error_count is None
        or snapshot.request_count < config.min_error_requests
    ):
        skipped.append("error_rate")
    else:
        error_rate = snapshot.error_count / snapshot.request_count

        evaluate_upper(
            rule_id="error_rate",
            metric="error_rate",
            value=error_rate,
            warning=config.error_rate_warning,
            critical=config.error_rate_critical,
            eligible=True,
        )

    baseline = snapshot.expected_prediction_count

    if baseline is None or baseline < config.min_volume_baseline:
        skipped.append("inference_volume")
    else:
        ratio = snapshot.prediction_count / baseline

        if ratio < config.volume_critical_ratio:
            severity = Severity.CRITICAL
            threshold = config.volume_critical_ratio
        elif ratio < config.volume_warning_ratio:
            severity = Severity.WARNING
            threshold = config.volume_warning_ratio
        else:
            severity = None

        if severity is not None:
            add_alert(
                rule_id="inference_volume",
                severity=severity,
                metric="volume_ratio",
                value=ratio,
                threshold=threshold,
                message=("Inference volume is below the expected baseline"),
            )

    evaluate_upper(
        rule_id="prediction_drift",
        metric="population_stability_index",
        value=snapshot.population_stability_index,
        warning=config.psi_warning,
        critical=config.psi_critical,
        eligible=(
            snapshot.drift_sample_count is not None
            and snapshot.drift_sample_count >= config.min_drift_samples
        ),
    )

    return MonitoringResult(
        model_version=snapshot.model_version,
        evaluated_at=timestamp,
        observation_window_hours=(snapshot.observation_window_hours),
        sample_count=snapshot.prediction_count,
        alerts=tuple(alerts),
        skipped_rules=tuple(skipped),
    )
