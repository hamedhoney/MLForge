import logging
from collections.abc import Mapping
from typing import Any

from mlforge.monitoring.feature_storage import FeatureHistogramStore

logger = logging.getLogger(__name__)


def record_feature_distribution(
    store: FeatureHistogramStore | None,
    *,
    model_version: str,
    features: Mapping[str, Any],
) -> bool:
    """Record feature bins without interrupting model inference."""
    if store is None:
        return False

    try:
        store.record(
            model_version=model_version,
            features=dict(features),
        )
        return True
    except Exception:
        logger.exception("Failed to record production feature histogram")
        return False
