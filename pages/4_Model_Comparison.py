import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="MLForge | Model Comparison",
    page_icon="📈",
    layout="wide",
)

API_URL = st.secrets.get(
    "API_URL", os.getenv("API_URL", "")
).rstrip("/")

TOKEN = st.secrets.get(
    "MONITORING_TOKEN",
    os.getenv("MONITORING_TOKEN", ""),
)


def load_comparison(
    version_a: str,
    version_b: str,
    days: int,
) -> dict:
    """Retrieve authenticated production telemetry comparison."""
    params = urlencode(
        {
            "version_a": version_a,
            "version_b": version_b,
            "days": days,
        }
    )

    request = Request(
        f"{API_URL}/monitoring/compare?{params}",
        headers={
            "Accept": "application/json",
            "X-Monitoring-Token": TOKEN,
        },
    )

    try:
        with urlopen(request, timeout=60) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(
            f"Comparison API returned HTTP {exc.code}"
        ) from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            "Unable to reach the comparison API"
        ) from exc


def display_metric(
    label: str,
    value: float | None,
    *,
    percent: bool = False,
    milliseconds: bool = False,
) -> str:
    """Format a telemetry metric."""
    if value is None:
        return "N/A"

    if percent:
        return f"{value:.1%}"

    if milliseconds:
        return f"{value:.2f} ms"

    return f"{value:,.0f}"


st.title("Production Model Comparison")

st.caption(
    "Compare observed inference telemetry across model versions. "
    "These metrics do not measure predictive accuracy."
)

if not API_URL or not TOKEN:
    st.error(
        "Configure API_URL and MONITORING_TOKEN "
        "in Streamlit Secrets."
    )
    st.stop()

with st.form("comparison_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        version_a = st.text_input(
            "Baseline model",
            value="v0.3.1",
        ).strip()

    with col2:
        version_b = st.text_input(
            "Comparison model",
            value="v0.4.4",
        ).strip()

    with col3:
        days = st.selectbox(
            "Observation window",
            [7, 30, 90, 180, 365],
            index=2,
        )

    submitted = st.form_submit_button(
        "Compare Models",
        width="stretch",
    )

if submitted:
    try:
        result = load_comparison(
            version_a,
            version_b,
            days,
        )
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()

    baseline = result["version_a"]
    candidate = result["version_b"]

    st.divider()
    st.subheader("Inference Volume")

    left, right = st.columns(2)

    left.metric(
        f"{version_a} predictions",
        baseline["predictions"],
    )
    right.metric(
        f"{version_b} predictions",
        candidate["predictions"],
    )

    if (
        baseline["predictions"] == 0
        or candidate["predictions"] == 0
    ):
        st.warning(
            "At least one model has no recorded predictions "
            "in this observation window. Some metrics "
            "cannot be compared."
        )

    metrics = [
        (
            "Mean latency",
            "mean_latency_ms",
            False,
            True,
        ),
        (
            "P95 latency",
            "p95_latency_ms",
            False,
            True,
        ),
        (
            "Mean churn probability",
            "mean_probability",
            True,
            False,
        ),
        (
            "Predicted churn rate",
            "predicted_churn_rate",
            True,
            False,
        ),
    ]

    st.subheader("Model Metrics")

    rows = []

    for label, key, percent, milliseconds in metrics:
        rows.append(
            {
                "Metric": label,
                version_a: display_metric(
                    label,
                    baseline[key],
                    percent=percent,
                    milliseconds=milliseconds,
                ),
                version_b: display_metric(
                    label,
                    candidate[key],
                    percent=percent,
                    milliseconds=milliseconds,
                ),
                "Difference (B - A)": display_metric(
                    label,
                    result["difference_b_minus_a"][key],
                    percent=percent,
                    milliseconds=milliseconds,
                ),
            }
        )

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Prediction Distribution Comparison")

    distribution = pd.DataFrame(
        {
            version_a: {
                "Mean churn probability": baseline[
                    "mean_probability"
                ],
                "Predicted churn rate": baseline[
                    "predicted_churn_rate"
                ],
            },
            version_b: {
                "Mean churn probability": candidate[
                    "mean_probability"
                ],
                "Predicted churn rate": candidate[
                    "predicted_churn_rate"
                ],
            },
        }
    )

    st.bar_chart(
        distribution,
        width="stretch",
    )

    st.subheader("Inference Latency Comparison")

    latency = pd.DataFrame(
        {
            version_a: {
                "Mean latency": baseline["mean_latency_ms"],
                "P95 latency": baseline["p95_latency_ms"],
            },
            version_b: {
                "Mean latency": candidate["mean_latency_ms"],
                "P95 latency": candidate["p95_latency_ms"],
            },
        }
    )

    st.bar_chart(
        latency,
        width="stretch",
    )

    st.info(
        "The two models may have served different customers "
        "or operated during different time periods. "
        "Observed differences are descriptive, not causal. "
        "Accuracy, recall, and model degradation cannot be "
        "determined without ground-truth outcomes."
    )

    with st.expander("Raw comparison response"):
        st.json(result)
