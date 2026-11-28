import os
from datetime import datetime

import pandas as pd
import streamlit as st

from api_client import (
    APIClientError,
    get_deployment_events,
    get_deployments,
    get_model_info,
)

REPOSITORY = "hamedhoney/MLForge"
API_URL = st.secrets.get("API_URL", os.getenv("API_URL", "")).rstrip("/")
TOKEN = st.secrets.get(
    "MONITORING_TOKEN",
    os.getenv("MONITORING_TOKEN", ""),
)

# Verified historical backfill from the original promotion.
HISTORICAL_RUNS = {46180672914}


def format_time(value: str | None) -> str:
    """Format a UTC timestamp without inventing missing dates."""
    if not value:
        return "Not recorded"

    try:
        timestamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return timestamp.strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        return str(value)


def source_of(record: dict) -> str:
    """Identify historical versus live audit records."""
    source = record.get("record_source")

    if source == "historical_backfill":
        return "Historical backfill"
    if source == "live":
        return "Live audit"

    if record.get("github_run_id") == 46180672914:
        return "Historical backfill"

    return "Source not exposed by API"


def github_url(run_id: int) -> str:
    return f"https://github.com/{REPOSITORY}/actions/runs/{run_id}"


def render_url(deployment_id: str) -> str:
    return f"https://dashboard.render.com/?deployment={deployment_id}"


st.set_page_config(
    page_title="MLForge | Deployment History",
    page_icon="📋",
    layout="wide",
)

st.title("Production Deployment History")
st.caption("Verified model promotions and lifecycle records stored in Neon PostgreSQL.")

if not API_URL:
    st.error("API_URL is not configured.")
    st.stop()

if not TOKEN:
    st.error("MONITORING_TOKEN is not configured.")
    st.stop()

if st.button("Refresh deployment history", width="content"):
    st.rerun()

try:
    model = get_model_info(API_URL)
    response = get_deployments(API_URL, TOKEN, limit=100)
except APIClientError as exc:
    st.error(f"Deployment history unavailable: {exc}")
    st.stop()

deployments = response.get("deployments", [])
current_version = model.get("model_version", "unknown")

verified = sum(row.get("status") == "verified" for row in deployments)

rollbacks = sum(
    row.get("status")
    in {
        "rolled_back",
        "rollback_failed",
    }
    for row in deployments
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Production Model", current_version)
col2.metric("Audited Promotions", len(deployments))
col3.metric("Verified Deployments", verified)
col4.metric("Rollback Outcomes", rollbacks)

st.divider()

if not deployments:
    st.info("No deployment audit records found.")
    st.stop()

st.subheader("Deployment Registry")

rows = []

for deployment in deployments:
    run_id = int(deployment["github_run_id"])

    rows.append(
        {
            "Model": deployment.get("model_version"),
            "Previous": deployment.get("previous_version"),
            "Status": deployment.get("status"),
            "Source": source_of(deployment),
            "Reviewer": deployment.get("approved_by") or "Unknown",
            "Recorded at": format_time(deployment.get("created_at")),
            "GitHub Actions": github_url(run_id),
            "Render deployment": (
                deployment.get("render_deployment_id") or "Not recorded"
            ),
        }
    )

frame = pd.DataFrame(rows)

st.dataframe(
    frame,
    hide_index=True,
    width="stretch",
    column_config={
        "GitHub Actions": st.column_config.LinkColumn(
            "GitHub Actions",
            display_text="View run",
        ),
    },
)

st.caption(
    "Recorded at is the audit record creation time. "
    "For historical backfills, it is not necessarily "
    "the original deployment time."
)

st.divider()
st.subheader("Deployment Timeline")

timeline = pd.DataFrame(
    [
        {
            "Timestamp": pd.to_datetime(
                row.get("deployed_at") or row.get("created_at"),
                utc=True,
                errors="coerce",
            ),
            "Model": row.get("model_version"),
            "Status": row.get("status"),
        }
        for row in deployments
    ]
)

timeline = timeline.dropna(subset=["Timestamp"])

if not timeline.empty:
    timeline = timeline.sort_values("Timestamp")
    timeline["Deployment"] = 1
    st.bar_chart(
        timeline.set_index("Timestamp")[["Deployment"]],
        width="stretch",
    )
    st.caption(
        "Bars represent recorded deployment audit entries, "
        "not inference volume or model performance."
    )
else:
    st.info("No timestamps available for the timeline.")

st.divider()
st.subheader("Deployment Details")

options = {
    (f"{row['model_version']} | Run {row['github_run_id']} | {row['status']}"): row
    for row in deployments
}

selected = st.selectbox(
    "Select deployment",
    list(options),
)

deployment = options[selected]
run_id = int(deployment["github_run_id"])
deployment_id = deployment.get("render_deployment_id")

left, right = st.columns(2)

with left:
    st.write("**Model version:**", deployment["model_version"])
    st.write(
        "**Previous champion:**",
        deployment.get("previous_version"),
    )
    st.write("**Status:**", deployment.get("status"))
    st.write("**Source:**", source_of(deployment))
    st.write(
        "**Reviewer:**",
        deployment.get("approved_by") or "Unknown",
    )

with right:
    st.write("**GitHub run:**", run_id)
    st.write(
        "**Render deployment ID:**",
        deployment_id or "Not recorded",
    )
    st.write(
        "**Original deployment time:**",
        format_time(deployment.get("deployed_at")),
    )
    st.write(
        "**Backfilled at:**",
        format_time(deployment.get("backfilled_at")),
    )
    st.write(
        "**Training commit:**",
        deployment.get("training_commit") or "Not recorded",
    )

st.link_button(
    "View GitHub Actions Run",
    github_url(run_id),
)

st.divider()
st.subheader("Lifecycle Events")

try:
    result = get_deployment_events(
        API_URL,
        TOKEN,
        run_id,
    )
    events = result.get("events", [])

except APIClientError as exc:
    if "HTTP 404" in str(exc):
        events = []
    else:
        st.warning(f"Lifecycle events unavailable: {exc}")
        events = []

if events:
    event_frame = pd.DataFrame(events)

    if "timestamp" in event_frame:
        event_frame["timestamp"] = event_frame["timestamp"].map(format_time)

    st.dataframe(
        event_frame,
        hide_index=True,
        width="stretch",
    )
else:
    if source_of(deployment) == "Historical backfill":
        st.info(
            "This deployment was imported from verified "
            "historical evidence. No live lifecycle events "
            "were recorded at the time."
        )
    else:
        st.info("No lifecycle events recorded.")

with st.expander("Raw deployment audit"):
    st.json(deployment)

st.caption("MLForge | GitHub Actions · Render · Neon PostgreSQL")
