import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FeatureBins:
    """Fixed histogram definition."""

    name: str
    kind: str
    bins: tuple


FEATURE_SCHEMAS = {
    "tenure": FeatureBins(
        "tenure",
        "numeric",
        (0, 6, 12, 24, 48, 72),
    ),
    "MonthlyCharges": FeatureBins(
        "MonthlyCharges",
        "numeric",
        (0, 25, 50, 75, 100, 150),
    ),
    "TotalCharges": FeatureBins(
        "TotalCharges",
        "numeric",
        (0, 500, 1500, 3000, 5000, 10000),
    ),
    "Contract": FeatureBins(
        "Contract",
        "categorical",
        ("Month-to-month", "One year", "Two year"),
    ),
    "InternetService": FeatureBins(
        "InternetService",
        "categorical",
        ("DSL", "Fiber optic", "No"),
    ),
    "PaymentMethod": FeatureBins(
        "PaymentMethod",
        "categorical",
        (
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ),
    ),
}


def numeric_bin(value, edges: tuple) -> int:
    """Return a fixed numeric bin, including missing and overflow."""
    if value is None or value == "":
        return len(edges) + 1

    try:
        number = float(value)
    except (TypeError, ValueError):
        return len(edges) + 1

    if not math.isfinite(number):
        return len(edges) + 1

    for index, edge in enumerate(edges):
        if number < edge:
            return index

    return len(edges)


def categorical_bin(value, categories: tuple) -> int:
    """Return known category index or an unknown/missing bin."""
    if value is None:
        return len(categories)

    try:
        return categories.index(str(value))
    except ValueError:
        return len(categories)


def bin_features(features: dict) -> dict[str, int]:
    """Convert selected features into fixed histogram bins."""
    result = {}

    for name, schema in FEATURE_SCHEMAS.items():
        value = features.get(name)

        if schema.kind == "numeric":
            index = numeric_bin(value, schema.bins)
        else:
            index = categorical_bin(value, schema.bins)

        result[name] = index

    return result
