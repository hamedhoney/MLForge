import argparse
import json
import os
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from mlforge.monitoring.rules import (
    MonitoringSnapshot,
    evaluate_rules,
)

VERSION_PATTERN = re.compile(r"^v\d+\.\d+\.\d+$")


def request_json(
    base_url: str,
    path: str,
    *,
    token: str | None = None,
) -> dict:
    """Retrieve JSON from the configured HTTPS API."""
    if not base_url.startswith("https://"):
        raise ValueError("API_URL must use HTTPS")

    headers = {
        "Accept": "application/json",
        "User-Agent": "MLForge-Monitoring",
    }

    if token:
        headers["X-Monitoring-Token"] = token

    request = Request(
        base_url.rstrip("/") + path,
        headers=headers,
    )

    try:
        with urlopen(request, timeout=90) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Monitoring API returned HTTP {exc.code}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError("Monitoring API unavailable") from exc

    if not isinstance(result, dict):
        raise ValueError("Invalid monitoring API response")

    return result


def build_snapshot(
    *,
    model_version: str,
    summary: dict,
    history: dict,
    window_hours: int,
) -> MonitoringSnapshot:
    """Build a snapshot from observed production telemetry."""
    if not VERSION_PATTERN.fullmatch(model_version):
        raise ValueError("Invalid model version")

    if not 1 <= window_hours <= 24:
        raise ValueError("Invalid observation window")

    if summary.get("source") != "persistent_database":
        raise ValueError("Persistent telemetry is required for scheduled monitoring")

    points = history.get("points", [])

    if not isinstance(points, list):
        raise ValueError("Invalid monitoring history")

    # Daily aggregates cannot establish a precise six-hour window.
    # Do not use daily values as though they were hourly telemetry.
    #
    # Phase 8B therefore evaluates the most recent completed
    # 24-hour UTC observation period using the daily history API.
    #
    # Hourly monitoring requires a dedicated hourly aggregation
    # endpoint in a later phase.

    now = datetime.now(UTC)
    yesterday = (now - timedelta(days=1)).date().isoformat()

    matching = [point for point in points if point.get("date") == yesterday]

    if matching:
        point = matching[0]
        count = int(point["predictions"])
        mean_latency = point.get("mean_latency_ms")
        p95_latency = point.get("p95_latency_ms")
    else:
        count = 0
        mean_latency = None
        p95_latency = None

    return MonitoringSnapshot(
        model_version=model_version,
        observation_window_hours=24,
        prediction_count=count,
        mean_latency_ms=mean_latency,
        p95_latency_ms=p95_latency,
        request_count=None,
        error_count=None,
        expected_prediction_count=None,
        population_stability_index=None,
        drift_sample_count=None,
    )


def run_monitoring(
    *,
    api_url: str,
    token: str,
) -> dict:
    """Collect telemetry and evaluate monitoring rules."""
    if not token:
        raise ValueError("MONITORING_TOKEN is required")

    info = request_json(
        api_url,
        "/model/info",
    )

    model_version = info.get("model_version", "")

    if not VERSION_PATTERN.fullmatch(model_version):
        raise ValueError("Invalid production model version")

    summary = request_json(
        api_url,
        "/monitoring/summary?days=2",
        token=token,
    )

    params = urlencode(
        {
            "days": 2,
            "model_version": model_version,
        }
    )

    history = request_json(
        api_url,
        f"/monitoring/history?{params}",
        token=token,
    )

    snapshot = build_snapshot(
        model_version=model_version,
        summary=summary,
        history=history,
        window_hours=24,
    )

    result = evaluate_rules(snapshot)

    report = result.to_dict()

    report["source"] = "persistent_database"
    report["monitoring_mode"] = "daily_utc"
    report["schedule"] = "every_6_hours"
    report["note"] = (
        "The workflow executes every six hours but evaluates "
        "the previous completed UTC day. "
        "Error-rate, volume-baseline, and PSI rules are skipped "
        "until their required data sources are available."
    )

    return report


def main() -> int:
    """Execute monitoring and write a JSON report."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("monitoring-report.json"),
    )

    args = parser.parse_args()

    api_url = os.getenv("API_URL", "").rstrip("/")
    token = os.getenv("MONITORING_TOKEN", "")

    try:
        report = run_monitoring(
            api_url=api_url,
            token=token,
        )

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        args.output.write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )

        print(json.dumps(report, indent=2))

        if report["alert_count"]:
            print(f"Monitoring detected {report['alert_count']} alerts")

        return 0

    except Exception as exc:
        print(
            f"Monitoring failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
