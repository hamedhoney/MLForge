from mlforge.monitoring.feature_collection import (
    record_feature_distribution,
)


class FakeStore:
    def __init__(self, fail=False):
        self.fail = fail
        self.records = []

    def record(self, **kwargs):
        if self.fail:
            raise RuntimeError("Database unavailable")

        self.records.append(kwargs)


def test_feature_collection():
    store = FakeStore()

    result = record_feature_distribution(
        store,
        model_version="v0.4.4",
        features={
            "tenure": 18,
            "Contract": "One year",
        },
    )

    assert result is True
    assert len(store.records) == 1
    assert store.records[0]["model_version"] == "v0.4.4"


def test_missing_store():
    assert (
        record_feature_distribution(
            None,
            model_version="v0.4.4",
            features={"tenure": 18},
        )
        is False
    )


def test_storage_failure_does_not_raise():
    store = FakeStore(fail=True)

    result = record_feature_distribution(
        store,
        model_version="v0.4.4",
        features={"tenure": 18},
    )

    assert result is False
