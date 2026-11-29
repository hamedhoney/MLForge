import pandas as pd
import pytest

from mlforge.monitoring.feature_histograms import FEATURE_SCHEMAS
from mlforge.monitoring.feature_reference import build_reference


def sample_frame():
    return pd.DataFrame(
        {
            "tenure": [5, 18, 60],
            "MonthlyCharges": [20, 70, 120],
            "TotalCharges": [100, 2000, 8000],
            "Contract": [
                "Month-to-month",
                "One year",
                "Two year",
            ],
            "InternetService": [
                "DSL",
                "Fiber optic",
                "No",
            ],
            "PaymentMethod": [
                "Electronic check",
                "Mailed check",
                "Credit card (automatic)",
            ],
        }
    )


def test_reference_counts():
    reference = build_reference(
        sample_frame(),
        reference_id="training-v1",
        dataset_hash="a" * 64,
    )

    assert reference["sample_count"] == 3

    for feature in FEATURE_SCHEMAS:
        assert sum(reference["features"][feature]["counts"]) == 3


def test_numeric_histogram():
    reference = build_reference(
        sample_frame(),
        reference_id="training-v1",
        dataset_hash="a" * 64,
    )

    counts = reference["features"]["tenure"]["counts"]

    assert counts[1] == 1
    assert counts[3] == 1
    assert counts[5] == 1


def test_missing_feature_rejected():
    frame = sample_frame().drop(columns=["tenure"])

    with pytest.raises(ValueError, match="Missing reference"):
        build_reference(
            frame,
            reference_id="training-v1",
            dataset_hash="a" * 64,
        )


def test_empty_dataset_rejected():
    with pytest.raises(ValueError):
        build_reference(
            sample_frame().iloc[:0],
            reference_id="training-v1",
            dataset_hash="a" * 64,
        )
