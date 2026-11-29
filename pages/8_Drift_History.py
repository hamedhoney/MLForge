import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="MLForge | Drift History",
    page_icon="📉",
    layout="wide",
)

API_URL = st.secrets.get("API_URL", os.getenv("API_URL", "")).rstrip("/")
TOKEN = st.secrets.get(
    "MONITORING_TOKEN",
    os.getenv("MONITORING_TOKEN", ""),
)


@st.cache_data(ttl=120)
def fetch_json(path: str, token: str) -> dict:
    request = Request(
        f"{API_URL}{path}",
        headers={
            "Accept": "application/json",
            "X-Monitoring-Token": token,
        },
    )
    try:
        with urlopen(request, timeout=60) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Drift API returned HTTP {exc.code}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError("Drift API unavailable") from exc


st.title("Historical Feature Drift")
st.caption(
    "Persistent drift evaluations, sample coverage, "
    "and feature-level PSI/JS trends from Neon."
)

if not API_URL or not TOKEN:
    st.error("Configure API_URL and MONITORING_TOKEN.")
    st.stop()

if st.button("Refresh history", width="content"):
    fetch_json.clear()
    st.rerun()

try:
    payload = fetch_json(
        "/monitoring/drift/history?limit=200",
        TOKEN,
    )
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

evaluations = payload.get("evaluations", [])

if not evaluations:
    st.info("No persisted feature drift evaluations found.")
    st.stop()

frame = pd.DataFrame(evaluations)
frame["evaluated_at"] = pd.to_datetime(frame["evaluated_at"], utc=True)
frame["production_sample_count"] = pd.to_numeric(frame["production_sample_count"])

versions = sorted(frame["model_version"].unique())
selected_version = st.selectbox("Model version", versions)

filtered = frame[frame["model_version"] == selected_version].copy()

# Retain every evaluation in the registry, but use only
# the latest evaluation per completed observation window
# in the trend charts.
filtered = filtered.sort_values(
    ["evaluated_at", "id"],
    ascending=[False, False],
)

latest = filtered.drop_duplicates(
    subset=["window_start", "window_end_exclusive"],
    keep="first",
).sort_values("evaluated_at")

newest = filtered.iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Model", selected_version)
c2.metric("Recorded Runs", len(filtered))
c3.metric(
    "Latest Production Samples",
    int(newest["production_sample_count"]),
)
c4.metric(
    "Latest Status",
    str(newest["overall_status"]).replace("_", " ").title(),
)

if newest["overall_status"] == "insufficient_data":
    st.info(
        "The latest evaluation has insufficient observations. "
        "No reliable drift conclusion is available."
    )
elif newest["overall_status"] == "critical":
    st.error("Critical drift detected in the latest evaluation.")
elif newest["overall_status"] == "warning":
    st.warning("Drift warning in the latest evaluation.")
else:
    st.success("Latest evaluation did not exceed drift thresholds.")

st.divider()
st.subheader("Production Sample Coverage")

coverage = latest[["evaluated_at", "production_sample_count"]].set_index("evaluated_at")

st.line_chart(coverage, width="stretch")

st.caption(
    "Repeated runs for identical observation windows are "
    "deduplicated for visualization."
)

st.subheader("Drift Evaluation History")

columns = [
    "evaluated_at",
    "window_start",
    "window_end_exclusive",
    "production_sample_count",
    "overall_status",
    "critical_count",
    "warning_count",
    "insufficient_data_count",
    "github_run_id",
]

st.dataframe(
    filtered[columns],
    hide_index=True,
    width="stretch",
)

st.divider()
st.subheader("Feature Drift Trends")

# Fetch feature results for the most recent evaluations.
# Limit requests to avoid excessive database/API traffic.
details = []

with st.spinner("Loading feature drift history..."):
    for evaluation_id in latest.tail(30)["id"]:
        try:
            result = fetch_json(
                f"/monitoring/drift/evaluations/{int(evaluation_id)}",
                TOKEN,
            )
        except RuntimeError as exc:
            st.warning(str(exc))
            break

        evaluation = result["evaluation"]

        for feature in result["features"]:
            details.append(
                {
                    **feature,
                    "evaluated_at": evaluation["evaluated_at"],
                    "evaluation_id": evaluation_id,
                }
            )

if details:
    detail_frame = pd.DataFrame(details)

    feature_names = sorted(detail_frame["feature_name"].unique())

    selected_feature = st.selectbox(
        "Feature",
        feature_names,
    )

    selected_data = detail_frame[
        detail_frame["feature_name"] == selected_feature
    ].copy()

    selected_data["evaluated_at"] = pd.to_datetime(
        selected_data["evaluated_at"], utc=True
    )

    valid = selected_data.dropna(subset=["score"])

    if valid.empty:
        st.info(
            "No statistically eligible drift scores are available for this feature."
        )
    else:
        valid = valid.sort_values("evaluated_at")

        st.line_chart(
            valid.set_index("evaluated_at")[["score"]],
            width="stretch",
        )

        st.caption(
            "Drift scores are descriptive. Repeated overlapping "
            "windows are not independent observations."
        )

    st.dataframe(
        selected_data[
            [
                "evaluated_at",
                "method",
                "status",
                "score",
                "reference_count",
                "current_count",
                "warning_threshold",
                "critical_threshold",
            ]
        ],
        hide_index=True,
        width="stretch",
    )

st.divider()
st.subheader("Evaluation Provenance")

options = {
    (
        f"Run {row['github_run_id']} | "
        f"{row['overall_status']} | "
        f"{row['window_end_exclusive']}"
    ): row
    for row in evaluations
    if row["model_version"] == selected_version
}

selected = st.selectbox(
    "Select evaluation",
    list(options),
)

evaluation = options[selected]

st.write("**Reference ID:**", evaluation["reference_id"])
st.write("**Dataset SHA-256:**", evaluation["dataset_sha256"])
st.write(
    "**Reference samples:**",
    evaluation["reference_sample_count"],
)
st.write(
    "**Production samples:**",
    evaluation["production_sample_count"],
)

st.link_button(
    "View GitHub Actions Evidence",
    (
        "https://github.com/hamedhoney/MLForge/actions/runs/"
        f"{evaluation['github_run_id']}"
    ),
)

with st.expander("Raw evaluation"):
    st.json(evaluation)

st.caption("MLForge | Historical Drift · Neon · GitHub Actions")
