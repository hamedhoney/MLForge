import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum


class DriftStatus(StrEnum):
    """Distribution drift severity."""

    STABLE = "stable"
    WARNING = "warning"
    CRITICAL = "critical"
    INSUFFICIENT_DATA = "insufficient_data"


@dataclass(frozen=True, slots=True)
class DriftThresholds:
    """Configurable distribution drift thresholds."""

    psi_warning: float = 0.10
    psi_critical: float = 0.25
    js_warning: float = 0.05
    js_critical: float = 0.15
    min_reference_samples: int = 100
    min_current_samples: int = 100
    smoothing: float = 1e-6


@dataclass(frozen=True, slots=True)
class DriftResult:
    """Result of a histogram distribution comparison."""

    feature: str
    method: str
    status: DriftStatus
    score: float | None
    reference_count: int
    current_count: int
    warning_threshold: float
    critical_threshold: float
    message: str

    def to_dict(self) -> dict:
        """Serialize the result."""
        return asdict(self)


def validate_counts(counts: Sequence[int]) -> None:
    """Validate nonnegative integer histogram counts."""
    if not isinstance(counts, (list, tuple)) or len(counts) < 2:
        raise ValueError("At least two histogram bins are required")

    if any(type(value) is not int or value < 0 for value in counts):
        raise ValueError("Histogram counts must be nonnegative integers")


def normalize(
    counts: Sequence[int],
    smoothing: float = 1e-6,
) -> list[float]:
    """Convert histogram counts into smoothed probabilities."""
    validate_counts(counts)

    if not math.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("Smoothing must be positive and finite")

    total = sum(counts)

    if total == 0:
        raise ValueError("Cannot normalize an empty histogram")

    denominator = total + smoothing * len(counts)

    return [(count + smoothing) / denominator for count in counts]


def population_stability_index(
    reference: Sequence[int],
    current: Sequence[int],
    smoothing: float = 1e-6,
) -> float:
    """Calculate PSI for identical ordered histogram bins."""
    if len(reference) != len(current):
        raise ValueError("Histogram bin counts differ")

    expected = normalize(reference, smoothing)
    observed = normalize(current, smoothing)

    return sum(
        (q - p) * math.log(q / p) for p, q in zip(expected, observed, strict=True)
    )


def jensen_shannon_divergence(
    reference: Sequence[int],
    current: Sequence[int],
    smoothing: float = 1e-6,
) -> float:
    """Calculate Jensen-Shannon divergence in bits."""
    if len(reference) != len(current):
        raise ValueError("Histogram bin counts differ")

    p = normalize(reference, smoothing)
    q = normalize(current, smoothing)

    midpoint = [(a + b) / 2 for a, b in zip(p, q, strict=True)]

    divergence = 0.0

    for a, b, middle in zip(p, q, midpoint, strict=True):
        divergence += 0.5 * a * math.log2(a / middle)
        divergence += 0.5 * b * math.log2(b / middle)

    return max(0.0, divergence)


def evaluate_drift(
    *,
    feature: str,
    reference: Sequence[int],
    current: Sequence[int],
    method: str = "psi",
    thresholds: DriftThresholds | None = None,
) -> DriftResult:
    """Evaluate distribution drift with sample-size safeguards."""
    config = thresholds or DriftThresholds()

    if not feature or len(feature) > 128:
        raise ValueError("Invalid feature name")

    validate_counts(reference)
    validate_counts(current)

    if len(reference) != len(current):
        raise ValueError("Histogram bin counts differ")

    if method == "psi":
        warning = config.psi_warning
        critical = config.psi_critical
        calculator = population_stability_index
    elif method == "js":
        warning = config.js_warning
        critical = config.js_critical
        calculator = jensen_shannon_divergence
    else:
        raise ValueError("Unsupported drift method")

    if not (
        math.isfinite(warning) and math.isfinite(critical) and 0 <= warning < critical
    ):
        raise ValueError("Invalid drift thresholds")

    if config.min_reference_samples < 1 or config.min_current_samples < 1:
        raise ValueError("Invalid minimum sample sizes")

    if not math.isfinite(config.smoothing) or config.smoothing <= 0:
        raise ValueError("Invalid smoothing")

    reference_count = sum(reference)
    current_count = sum(current)

    if (
        reference_count < config.min_reference_samples
        or current_count < config.min_current_samples
    ):
        return DriftResult(
            feature=feature,
            method=method,
            status=DriftStatus.INSUFFICIENT_DATA,
            score=None,
            reference_count=reference_count,
            current_count=current_count,
            warning_threshold=warning,
            critical_threshold=critical,
            message="Insufficient observations for drift evaluation",
        )

    score = calculator(
        reference,
        current,
        config.smoothing,
    )

    if score > critical:
        status = DriftStatus.CRITICAL
    elif score > warning:
        status = DriftStatus.WARNING
    else:
        status = DriftStatus.STABLE

    return DriftResult(
        feature=feature,
        method=method,
        status=status,
        score=score,
        reference_count=reference_count,
        current_count=current_count,
        warning_threshold=warning,
        critical_threshold=critical,
        message=f"{feature}: {status.value}",
    )
