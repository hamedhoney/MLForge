from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine, text

from mlforge.monitoring.feature_drift import (
    collect_production_histograms,
    evaluate_feature_drift,
)
from mlforge.monitoring.feature_histograms import FEATURE_SCHEMAS


@pytest.fixture
def database(tmp_path):
    url = f"sqlite:///{tmp_path / 'histograms.db'}"
    engine = create_engine(url)

    with engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE feature_histogram_counts (
                    model_version TEXT NOT NULL,
                    observation_day DATE NOT NULL,
                    feature_name TEXT NOT NULL,
                    bin_index INTEGER NOT NULL,
                    count INTEGER NOT NULL
                )
                """
            )
        )

        for name in FEATURE_SCHEMAS:
            connection.execute(
                text(
                    """
                    INSERT INTO feature_histogram_counts
                    VALUES (
                        'v0.4.4',
                        '2026-11-28',
                        :name,
                        0,
                        150
                    )
                    """
                ),
                {"name": name},
            )

    engine.dispose()
    return url


def test_collect_production_histograms(database):
    result = collect_production_histograms(
        database,
        model_version="v0.4.4",
        days=30,
        end_at=datetime(2026, 11, 29, tzinfo=UTC),
    )

    assert result["sample_count"] == 150
    assert len(result["features"]) == len(FEATURE_SCHEMAS)

    for feature in result["features"].values():
        assert sum(feature["counts"]) == 150


def test_invalid_version(database):
    with pytest.raises(ValueError):
        collect_production_histograms(
            database,
            model_version="invalid",
        )


def test_invalid_window(database):
    with pytest.raises(ValueError):
        collect_production_histograms(
            database,
            model_version="v0.4.4",
            days=0,
        )


def test_insufficient_data():
    reference = {
        "schema_version": 1,
        "reference_id": "training-v0.4.4",
        "dataset_sha256": "a" * 64,
        "sample_count": 200,
        "features": {
            "tenure": {
                "bins": [0, 1],
                "counts": [100, 100],
                "method": "psi",
            }
        },
    }

    production = {
        "schema_version": 1,
        "model_version": "v0.4.4",
        "sample_count": 2,
        "window_start": "2026-11-01",
        "window_end_exclusive": "2026-11-29",
        "features": {
            "tenure": {
                "bins": [0, 1],
                "counts": [2, 0],
                "method": "psi",
            }
        },
    }

    report = evaluate_feature_drift(reference, production)

    assert report["overall_status"] == "insufficient_data"
    assert report["insufficient_data_count"] == 1
    assert report["critical_count"] == 0


def test_mismatched_bins():
    reference = {
        "schema_version": 1,
        "reference_id": "training",
        "dataset_sha256": "a" * 64,
        "sample_count": 200,
        "features": {
            "tenure": {
                "bins": [0, 1],
                "counts": [100, 100],
                "method": "psi",
            }
        },
    }

    production = {
        "schema_version": 1,
        "model_version": "v0.4.4",
        "sample_count": 200,
        "window_start": "2026-11-01",
        "window_end_exclusive": "2026-11-29",
        "features": {
            "tenure": {
                "bins": [0, 1, 2],
                "counts": [100, 50, 50],
                "method": "psi",
            }
        },
    }

    with pytest.raises(ValueError, match="bins differ"):
        evaluate_feature_drift(reference, production)
