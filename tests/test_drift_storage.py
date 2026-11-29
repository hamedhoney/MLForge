import copy

import pytest

from mlforge.monitoring.drift_storage import validate_report


@pytest.fixture
def report():
    return {
        "model_version": "v0.4.4",
        "reference_id": "v0.4.4-training-reference",
        "dataset_sha256": "a" * 64,
        "window_start": "2026-11-01",
        "window_end_exclusive": "2026-11-29",
        "evaluated_at": "2026-11-29T01:00:00+00:00",
        "reference_sample_count": 5634,
        "production_sample_count": 2,
        "feature_count": 1,
        "critical_count": 0,
        "warning_count": 0,
        "insufficient_data_count": 1,
        "overall_status": "insufficient_data",
        "results": [
            {
                "feature": "tenure",
                "method": "psi",
                "status": "insufficient_data",
                "score": None,
                "reference_count": 5634,
                "current_count": 2,
                "warning_threshold": 0.10,
                "critical_threshold": 0.25,
            }
        ],
    }


def test_valid_report(report):
    validate_report(report)


def test_invalid_version(report):
    report["model_version"] = "invalid"

    with pytest.raises(ValueError):
        validate_report(report)


def test_invalid_window(report):
    report["window_start"] = "2026-12-01"

    with pytest.raises(ValueError):
        validate_report(report)


def test_duplicate_features(report):
    report["results"].append(copy.deepcopy(report["results"][0]))
    report["feature_count"] = 2
    report["insufficient_data_count"] = 2

    with pytest.raises(ValueError, match="Duplicate"):
        validate_report(report)


def test_invalid_status(report):
    report["overall_status"] = "healthy"

    with pytest.raises(ValueError):
        validate_report(report)


def test_invalid_score(report):
    report["results"][0]["score"] = float("nan")

    with pytest.raises(ValueError):
        validate_report(report)


def test_inconsistent_counts(report):
    report["production_sample_count"] = 100

    with pytest.raises(ValueError):
        validate_report(report)


def test_warning_report(report):
    item = report["results"][0]
    item["status"] = "warning"
    item["score"] = 0.15

    report["warning_count"] = 1
    report["insufficient_data_count"] = 0
    report["overall_status"] = "warning"
    report["production_sample_count"] = 150
    item["current_count"] = 150

    validate_report(report)
