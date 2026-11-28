from datetime import UTC, datetime

from sqlalchemy import create_engine, text

from mlforge.monitoring.feature_histograms import bin_features


class FeatureHistogramStore:
    """Store daily aggregate counts for selected features."""

    def __init__(self, database_url: str):
        self.engine = create_engine(
            database_url,
            pool_pre_ping=True,
            pool_recycle=300,
        )

    def record(
        self,
        *,
        model_version: str,
        features: dict,
    ) -> None:
        """Increment histogram counts for one inference request."""
        if not model_version or len(model_version) > 64:
            raise ValueError("Invalid model version")

        if not isinstance(features, dict):
            raise ValueError("Invalid features")

        day = datetime.now(UTC).date()
        binned = bin_features(features)

        with self.engine.begin() as connection:
            for name, index in binned.items():
                connection.execute(
                    text(
                        """
                        INSERT INTO public.feature_histogram_counts (
                            model_version,
                            observation_day,
                            feature_name,
                            bin_index,
                            count
                        )
                        VALUES (
                            :version,
                            :day,
                            :feature,
                            :bin_index,
                            1
                        )
                        ON CONFLICT (
                            model_version,
                            observation_day,
                            feature_name,
                            bin_index
                        )
                        DO UPDATE SET
                            count =
                                feature_histogram_counts.count + 1,
                            updated_at = NOW()
                        """
                    ),
                    {
                        "version": model_version,
                        "day": day,
                        "feature": name,
                        "bin_index": index,
                    },
                )

    def close(self) -> None:
        """Dispose database connections."""
        self.engine.dispose()
