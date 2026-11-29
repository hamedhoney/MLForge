import io
import json
import os
import zipfile
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="MLForge | Feature Drift",
    page_icon="📊",
    layout="wide",
)

REPOSITORY = "hamedhoney/MLForge"
WORKFLOW = "feature-drift.yml"
ARTIFACT_NAME = "mlforge-feature-drift"

GITHUB_TOKEN = st.secrets.get(
    "GITHUB_TOKEN",
    os.getenv("GITHUB_TOKEN", ""),
)
st.write("GitHub token configured:", bool(GITHUB_TOKEN))
st.write("Token length:", len(GITHUB_TOKEN))


def github_request(url: str) -> bytes:
    """Download GitHub API data and safely follow artifact redirects."""
    from urllib.parse import urlsplit
    from urllib.request import HTTPRedirectHandler, build_opener

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "MLForge-Drift-Dashboard",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"

    class SafeRedirectHandler(HTTPRedirectHandler):
        """Remove authentication when redirecting to artifact storage."""

        def redirect_request(
            self,
            req,
            fp,
            code,
            msg,
            headers,
            newurl,
        ):
            redirected = super().redirect_request(req, fp, code, msg, headers, newurl)

            if redirected is not None:
                original_host = urlsplit(req.full_url).hostname
                new_host = urlsplit(newurl).hostname

                if original_host != new_host:
                    redirected.remove_header("Authorization")

            return redirected

    opener = build_opener(SafeRedirectHandler())

    request = Request(url, headers=headers)

    try:
        with opener.open(request, timeout=60) as response:
            return response.read()
    except HTTPError as exc:
        endpoint = urlsplit(url).path
        raise RuntimeError(f"GitHub HTTP {exc.code} at {endpoint}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError("GitHub artifact download unavailable") from exc


def github_json(url: str) -> dict:
    """Retrieve a GitHub API JSON response."""
    result = json.loads(github_request(url))

    if not isinstance(result, dict):
        raise RuntimeError("Unexpected GitHub API response")

    return result


@st.cache_data(ttl=300)
def load_drift_report() -> tuple[dict, dict, dict]:
    """Load the latest successful workflow's drift artifacts."""
    runs_url = (
        f"https://api.github.com/repos/{REPOSITORY}"
        f"/actions/workflows/{WORKFLOW}/runs"
        "?status=success&per_page=10"
    )

    runs = github_json(runs_url).get("workflow_runs", [])

    if not runs:
        raise RuntimeError("No successful feature drift workflow found")

    for run in runs:
        run_id = run["id"]

        artifacts_url = (
            f"https://api.github.com/repos/{REPOSITORY}/actions/runs/{run_id}/artifacts"
        )

        artifacts = github_json(artifacts_url).get("artifacts", [])

        matching = [
            artifact
            for artifact in artifacts
            if artifact.get("name") == ARTIFACT_NAME
            and not artifact.get("expired", False)
        ]

        if not matching:
            continue

        artifact = matching[0]

        archive = github_request(artifact["archive_download_url"])

        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            names = bundle.namelist()

            def read_json(
                filename: str,
                archive_names: tuple[str, ...] = tuple(names),
            ) -> dict:
                matches = [
                    name
                    for name in archive_names
                    if name == filename or name.endswith("/" + filename)
                ]

                if len(matches) != 1:
                    raise RuntimeError(f"Missing or ambiguous artifact: {filename}")

                return json.loads(bundle.read(matches[0]))

            report = read_json("feature-drift.json")
            reference = read_json("feature-reference.json")
            production = read_json("production-histograms.json")

        return report, reference, production

    raise RuntimeError("No usable feature drift artifact found")


def format_score(value: float | None) -> str:
    """Format drift scores without hiding missing data."""
    if value is None:
        return "N/A"

    return f"{value:.4f}"


st.title("Production Feature Drift")
st.caption(
    "Training-reference versus production feature distributions. "
    "PSI for numeric features and Jensen-Shannon divergence "
    "for categorical features."
)

if st.button("Refresh drift report", width="content"):
    load_drift_report.clear()
    st.rerun()

try:
    report, reference, production = load_drift_report()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

model_version = report.get("model_version", "Unknown")
status = report.get("overall_status", "Unknown")
reference_count = report.get("reference_sample_count", 0)
production_count = report.get("production_sample_count", 0)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Model", model_version)
c2.metric("Reference Samples", reference_count)
c3.metric("Production Samples", production_count)
c4.metric("Drift Status", status.replace("_", " ").title())

if status == "critical":
    st.error("Critical distribution drift detected.")
elif status == "warning":
    st.warning("Potential distribution drift detected.")
elif status == "insufficient_data":
    st.info(
        "Insufficient production observations for reliable "
        "drift evaluation. No drift conclusion can be drawn."
    )
else:
    st.success("No distribution drift exceeded configured thresholds.")

st.divider()
st.subheader("Feature Drift Results")

results = report.get("results", [])

if not results:
    st.info("No feature drift results available.")
    st.stop()

frame = pd.DataFrame(results)

display = frame[
    [
        "feature",
        "method",
        "status",
        "score",
        "reference_count",
        "current_count",
        "warning_threshold",
        "critical_threshold",
    ]
].copy()

display["score"] = display["score"].map(format_score)

st.dataframe(
    display.rename(
        columns={
            "feature": "Feature",
            "method": "Method",
            "status": "Status",
            "score": "Drift Score",
            "reference_count": "Reference N",
            "current_count": "Production N",
            "warning_threshold": "Warning",
            "critical_threshold": "Critical",
        }
    ),
    hide_index=True,
    width="stretch",
)

st.divider()
st.subheader("Feature Distributions")

features = sorted(reference.get("features", {}))

selected = st.selectbox(
    "Select feature",
    features,
)

ref_feature = reference["features"][selected]
prod_feature = production["features"][selected]

reference_values = ref_feature["counts"]
production_values = prod_feature["counts"]

reference_total = sum(reference_values)
production_total = sum(production_values)

if production_total == 0:
    st.info(
        "No production observations are available "
        "for this feature in the selected window."
    )
else:
    bins = [str(value) for value in ref_feature["bins"]]

    chart = pd.DataFrame(
        {
            "Bin": bins,
            "Training Reference": [
                value / reference_total for value in reference_values
            ],
            "Production": [value / production_total for value in production_values],
        }
    ).set_index("Bin")

    st.bar_chart(
        chart,
        width="stretch",
    )

    st.caption(
        "Values are normalized bin frequencies. Bins follow the fixed feature schema."
    )

st.divider()
st.subheader("Evaluation Provenance")

st.write(
    "**Dataset SHA-256:**",
    report.get("dataset_sha256", "Not available"),
)

st.write(
    "**Reference ID:**",
    report.get("reference_id", "Not available"),
)

st.write(
    "**Observation window:**",
    report.get("window_start"),
    "to",
    report.get("window_end_exclusive"),
    "(exclusive)",
)

st.write(
    "**Evaluated at:**",
    report.get("evaluated_at", "Not available"),
)

with st.expander("Raw drift report"):
    st.json(report)

st.caption("MLForge | Feature Drift · GitHub Actions · Neon PostgreSQL")
