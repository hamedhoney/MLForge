from mlforge.monitoring.feature_histograms import (
    FEATURE_SCHEMAS,
    bin_features,
    categorical_bin,
    numeric_bin,
)


def test_numeric_bin():
    edges = (0, 10, 20)

    assert numeric_bin(-1, edges) == 0
    assert numeric_bin(0, edges) == 1
    assert numeric_bin(10, edges) == 2
    assert numeric_bin(30, edges) == 3
    assert numeric_bin(None, edges) == 4


def test_categorical_bin():
    categories = ("A", "B", "C")

    assert categorical_bin("A", categories) == 0
    assert categorical_bin("C", categories) == 2
    assert categorical_bin("unknown", categories) == 3
    assert categorical_bin(None, categories) == 3


def test_feature_schema():
    assert "tenure" in FEATURE_SCHEMAS
    assert "Contract" in FEATURE_SCHEMAS


def test_bin_features():
    result = bin_features(
        {
            "tenure": 18,
            "MonthlyCharges": 70,
            "TotalCharges": 2000,
            "Contract": "One year",
            "InternetService": "DSL",
            "PaymentMethod": "Electronic check",
        }
    )

    assert result["tenure"] == 3
    assert result["Contract"] == 1
    assert result["InternetService"] == 0


def test_missing_features():
    result = bin_features({})

    assert len(result) == len(FEATURE_SCHEMAS)
    assert all(isinstance(index, int) for index in result.values())
