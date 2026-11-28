import math

import pytest

from mlforge.monitoring.distribution_drift import (
    DriftStatus,
    DriftThresholds,
    evaluate_drift,
    jensen_shannon_divergence,
    population_stability_index,
)
from mlforge.monitoring.drift_cli import compare_histograms


def test_identical_psi():
    assert population_stability_index(
        [100, 200, 300],
        [100, 200, 300],
    ) == pytest.approx(0.0)


def test_identical_js():
    assert jensen_shannon_divergence(
        [100, 200],
        [100, 200],
    ) == pytest.approx(0.0)


def test_js_symmetry():
    first = [80, 20]
    second = [20, 80]

    assert jensen_shannon_divergence(first, second) == pytest.approx(
        jensen_shannon_divergence(second, first)
    )


def test_js_bounded():
    score = jensen_shannon_divergence(
        [100, 0],
        [0, 100],
    )

    assert 0 <= score <= 1


def test_psi_nonnegative():
    score = population_stability_index(
        [100, 100],
        [180, 20],
    )

    assert math.isfinite(score)
    assert score >= 0


def test_stable_distribution():
    result = evaluate_drift(
        feature="prediction_probability",
        reference=[100, 100],
        current=[100, 100],
    )

    assert result.status == DriftStatus.STABLE
    assert result.score == pytest.approx(0.0)


def test_critical_drift():
    result = evaluate_drift(
        feature="prediction_probability",
        reference=[100, 100],
        current=[190, 10],
    )

    assert result.status == DriftStatus.CRITICAL


def test_insufficient_samples():
    result = evaluate_drift(
        feature="prediction_probability",
        reference=[100, 100],
        current=[2, 3],
    )

    assert result.status == DriftStatus.INSUFFICIENT_DATA
    assert result.score is None


def test_custom_thresholds():
    result = evaluate_drift(
        feature="contract",
        reference=[100, 100],
        current=[130, 70],
        method="js",
        thresholds=DriftThresholds(
            js_warning=0.001,
            js_critical=0.5,
        ),
    )

    assert result.status == DriftStatus.WARNING


@pytest.mark.parametrize(
    ("reference", "current"),
    [
        ([10, 20], [10]),
        ([10, -1], [10, 10]),
        ([10, 1.5], [10, 10]),
        ([0, 0], [10, 10]),
    ],
)
def test_invalid_histograms(reference, current):
    with pytest.raises(ValueError):
        population_stability_index(reference, current)


def test_histogram_schema_mismatch():
    reference = {
        "schema_version": 1,
        "features": {
            "probability": {
                "bins": ["low", "high"],
                "counts": [100, 100],
                "method": "psi",
            }
        },
    }

    current = {
        "schema_version": 1,
        "features": {
            "probability": {
                "bins": ["low", "medium"],
                "counts": [100, 100],
                "method": "psi",
            }
        },
    }

    with pytest.raises(ValueError, match="bins differ"):
        compare_histograms(reference, current)


def test_full_comparison():
    reference = {
        "schema_version": 1,
        "reference_id": "training-v1",
        "features": {
            "probability": {
                "bins": ["low", "high"],
                "counts": [100, 100],
                "method": "psi",
            }
        },
    }

    current = {
        "schema_version": 1,
        "model_version": "v0.4.4",
        "features": {
            "probability": {
                "bins": ["low", "high"],
                "counts": [190, 10],
                "method": "psi",
            }
        },
    }

    report = compare_histograms(reference, current)

    assert report["critical_count"] == 1
    assert report["feature_count"] == 1
    assert report["model_version"] == "v0.4.4"
