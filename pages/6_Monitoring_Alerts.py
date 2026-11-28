import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="MLForge | Monitoring Alerts",
    page_icon="🚨",
    layout="wide",
)

API_URL = st.secrets.get("API_URL", os.getenv("API_URL", "")).rstrip("/")

TOKEN = st.secrets.get(
    "MONITORING_TOKEN",
    os.getenv("MONITORING_TOKEN", ""),
)


@st.cache_data(ttl=120)
def fetch_monitoring(path: str) -> dict:
    request = Request(
        f"{API_URL}{path}",
        headers={
            "Accept": "application/json",
            "X-Monitoring-Token": TOKEN,
        },
    )

    try:
        with urlopen(request, timeout=60) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Monitoring API returned HTTP {exc.code}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError("Monitoring API unavailable") from exc


def observation_day(value: str) -> str:
    """Return the completed UTC day evaluated by Phase 8B."""
    timestamp = pd.to_datetime(value, utc=True)
    return (timestamp - pd.Timedelta(days=1)).date().isoformat()


st.title("Production Monitoring Alerts")
st.caption("Persistent monitoring evaluations and alerts from Neon PostgreSQL.")

if not API_URL or not TOKEN:
    st.error("Configure API_URL and MONITORING_TOKEN.")
    st.stop()

if st.button("Refresh monitoring", width="content"):
    fetch_monitoring.clear()
    st.rerun()

try:
    evaluations_response = fetch_monitoring("/monitoring/evaluations?limit=200")
    alerts_response = fetch_monitoring("/monitoring/alerts?limit=200")
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

evaluations = evaluations_response.get("evaluations", [])
alerts = alerts_response.get("alerts", [])

if not evaluations:
    st.info(
        "No monitoring evaluations recorded yet. "
        "Run MLForge Scheduled Production Monitoring."
    )
    st.stop()

frame = pd.DataFrame(evaluations)
frame["evaluated_at"] = pd.to_datetime(frame["evaluated_at"], utc=True)
frame["observation_day"] = frame["evaluated_at"].map(observation_day)

# Each scheduled run is retained, but repeated evaluations
# of the same model and completed UTC day are grouped.
frame = frame.sort_values(
    ["evaluated_at", "id"],
    ascending=[False, False],
)

latest = frame.drop_duplicates(
    subset=["model_version", "observation_day"],
    keep="first",
).copy()

latest["alert_count"] = latest["alert_count"].astype(int)
latest["critical_count"] = latest["critical_count"].astype(int)

total_alerts = int(latest["alert_count"].sum())
insufficient = int((latest["status"] == "insufficient_data").sum())
critical = int(latest["critical_count"].sum())

c1, c2, c3, c4 = st.columns(4)

c1.metric("Monitoring Runs", len(frame))
c2.metric("Distinct Observation Days", len(latest))
c3.metric("Alerts in Latest Checks", total_alerts)
c4.metric("Insufficient Data", insufficient)

if critical:
    st.error(f"{critical} critical alert(s) in latest evaluations.")
elif total_alerts:
    st.warning(f"{total_alerts} alert(s) in latest evaluations.")
elif insufficient == len(latest):
    st.info(
        "All latest evaluations lack sufficient data. "
        "No alerts does not establish system health."
    )
else:
    st.success(
        "No alerts in the latest evaluations with sufficient monitoring coverage."
    )

st.divider()
st.subheader("Monitoring Coverage")

coverage = latest[
    [
        "observation_day",
        "model_version",
        "status",
        "sample_count",
        "evaluated_rules",
        "alert_count",
        "critical_count",
    ]
].rename(
    columns={
        "observation_day": "Observation Day",
        "model_version": "Model",
        "status": "Status",
        "sample_count": "Predictions",
        "evaluated_rules": "Rules Evaluated",
        "alert_count": "Alerts",
        "critical_count": "Critical",
    }
)

st.dataframe(
    coverage,
    hide_index=True,
    width="stretch",
)

st.subheader("Monitoring Coverage Over Time")

coverage_chart = latest.copy()
coverage_chart["observation_day"] = pd.to_datetime(
    coverage_chart["observation_day"], utc=True
)

daily = coverage_chart.groupby("observation_day")["evaluated_rules"].sum().sort_index()

st.bar_chart(
    daily,
    width="stretch",
)

st.caption(
    "Coverage counts evaluated rules, not triggered alerts. "
    "Repeated six-hour checks of the same UTC day are grouped."
)

st.divider()
st.subheader("Triggered Alerts")

if alerts:
    alert_frame = pd.DataFrame(alerts)

    latest_ids = set(latest["id"].astype(int))
    alert_frame["is_latest_check"] = (
        alert_frame["evaluation_id"].astype(int).isin(latest_ids)
    )

    st.dataframe(
        alert_frame[
            [
                "triggered_at",
                "model_version",
                "severity",
                "rule_id",
                "observed_value",
                "threshold",
                "message",
                "is_latest_check",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
else:
    st.info("No monitoring alerts have been recorded.")

st.divider()
st.subheader("Evaluation Details")

options = {
    (f"{row['model_version']} | Run {row['github_run_id']} | {row['status']}"): row
    for row in evaluations
}

selected = st.selectbox(
    "Select evaluation",
    list(options),
)

evaluation = options[selected]

st.write("**Status:**", evaluation["status"])
st.write(
    "**Evaluated rules:**",
    evaluation["evaluated_rules"],
)
st.write(
    "**Skipped rules:**",
    ", ".join(evaluation["skipped_rules"]) or "None",
)

st.link_button(
    "View GitHub Actions Run",
    (
        "https://github.com/hamedhoney/MLForge/"
        f"actions/runs/{evaluation['github_run_id']}"
    ),
)

with st.expander("Raw evaluation"):
    st.json(evaluation)

st.caption("MLForge | Monitoring · GitHub Actions · Neon PostgreSQL")
