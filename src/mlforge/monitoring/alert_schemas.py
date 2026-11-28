from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class Severity(StrEnum):
    """Monitoring alert severity."""

    WARNING = "warning"
    CRITICAL = "critical"


class AlertStatus(StrEnum):
    """Lifecycle status of a monitoring alert."""

    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"


@dataclass(frozen=True, slots=True)
class MonitoringAlert:
    """One triggered monitoring rule."""

    rule_id: str
    severity: Severity
    model_version: str
    metric: str
    observed_value: float
    threshold: float
    message: str
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize an alert to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MonitoringResult:
    """Result of evaluating production monitoring rules."""

    model_version: str
    evaluated_at: str
    observation_window_hours: int
    sample_count: int
    alerts: tuple[MonitoringAlert, ...]
    skipped_rules: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """Return whether no monitoring alerts were triggered."""
        return not self.alerts

    def to_dict(self) -> dict[str, Any]:
        """Serialize monitoring results."""
        return {
            "model_version": self.model_version,
            "evaluated_at": self.evaluated_at,
            "observation_window_hours": self.observation_window_hours,
            "sample_count": self.sample_count,
            "passed": self.passed,
            "alert_count": len(self.alerts),
            "alerts": [alert.to_dict() for alert in self.alerts],
            "skipped_rules": list(self.skipped_rules),
        }


def utc_timestamp() -> str:
    """Return the current UTC timestamp."""
    return datetime.now(UTC).isoformat()
