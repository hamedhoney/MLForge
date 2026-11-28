import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path

from sqlalchemy import create_engine, text

RULE_COUNT = 5
VALID_RULES = {
    "mean_latency",
    "p95_latency",
    "error_rate",
    "inference_volume",
    "prediction_drift",
}


def database_url() -> str:
    """Read the existing Neon connection from GitHub Actions."""
    url = os.getenv("MLFORGE_AUDIT_DATABASE_URL") or os.getenv("DATABASE_URL", "")

    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)

    if not url.startswith("postgresql+psycopg://"):
        raise RuntimeError("PostgreSQL database URL is required")

    return url


def validate_report(report: dict) -> str:
    """Validate a monitoring report and determine its outcome."""
    if not isinstance(report, dict):
        raise ValueError("Invalid monitoring report")

    skipped = report.get("skipped_rules")
    alerts = report.get("alerts")

    if not isinstance(skipped, list) or not isinstance(alerts, list):
        raise ValueError("Invalid monitoring rule results")

    if len(skipped) != len(set(skipped)) or not set(skipped).issubset(VALID_RULES):
        raise ValueError("Invalid skipped rules")

    if len(alerts) != report.get("alert_count"):
        raise ValueError("Alert count mismatch")

    if not isinstance(report.get("model_version"), str):
        raise ValueError("Invalid model version")

    if not report["model_version"]:
        raise ValueError("Missing model version")

    sample_count = report.get("sample_count")
    hours = report.get("observation_window_hours")

    if type(sample_count) is not int or sample_count < 0:
        raise ValueError("Invalid sample count")

    if type(hours) is not int or hours <= 0:
        raise ValueError("Invalid observation window")

    datetime.fromisoformat(report["evaluated_at"].replace("Z", "+00:00"))

    seen = set()

    for alert in alerts:
        rule = alert["rule_id"]

        if rule not in VALID_RULES or rule in seen:
            raise ValueError("Invalid or duplicate alert rule")

        if rule in skipped:
            raise ValueError("Alert belongs to skipped rule")

        seen.add(rule)

        if alert["severity"] not in ("warning", "critical"):
            raise ValueError("Invalid alert severity")

        if alert["model_version"] != report["model_version"]:
            raise ValueError("Alert model mismatch")

        if not isinstance(alert["message"], str):
            raise ValueError("Invalid alert message")

        for field in ("observed_value", "threshold"):
            value = float(alert[field])
            if not math.isfinite(value):
                raise ValueError("Non-finite alert metric")

        datetime.fromisoformat(alert["timestamp"].replace("Z", "+00:00"))

    evaluated = RULE_COUNT - len(skipped)

    if evaluated == 0:
        return "insufficient_data"

    if alerts:
        return "alerting"

    return "healthy"


def persist_report(
    *,
    run_id: int,
    report_path: Path,
    url: str | None = None,
) -> dict:
    """Insert an evaluation and its alerts exactly once."""
    if type(run_id) is not int or run_id <= 0:
        raise ValueError("Invalid GitHub Actions run ID")

    raw = report_path.read_bytes()
    report = json.loads(raw)
    status = validate_report(report)

    digest = hashlib.sha256(raw).hexdigest()
    skipped = report["skipped_rules"]
    evaluated = RULE_COUNT - len(skipped)

    engine = create_engine(
        url or database_url(),
        pool_pre_ping=True,
        pool_recycle=300,
    )

    try:
        with engine.begin() as connection:
            inserted = connection.execute(
                text(
                    """
                    INSERT INTO public.monitoring_evaluations (
                        github_run_id,
                        model_version,
                        evaluated_at,
                        observation_window_hours,
                        sample_count,
                        status,
                        evaluated_rules,
                        skipped_rules,
                        report_sha256
                    )
                    VALUES (
                        :run_id,
                        :version,
                        :evaluated_at,
                        :hours,
                        :sample_count,
                        :status,
                        :evaluated_rules,
                        CAST(:skipped AS JSONB),
                        :digest
                    )
                    ON CONFLICT (github_run_id) DO NOTHING
                    RETURNING id
                    """
                ),
                {
                    "run_id": run_id,
                    "version": report["model_version"],
                    "evaluated_at": report["evaluated_at"],
                    "hours": report["observation_window_hours"],
                    "sample_count": report["sample_count"],
                    "status": status,
                    "evaluated_rules": evaluated,
                    "skipped": json.dumps(skipped),
                    "digest": digest,
                },
            ).scalar_one_or_none()

            existing = (
                connection.execute(
                    text(
                        """
                    SELECT id, report_sha256, status
                    FROM public.monitoring_evaluations
                    WHERE github_run_id = :run_id
                    """
                    ),
                    {"run_id": run_id},
                )
                .mappings()
                .one()
            )

            if existing["report_sha256"] != digest:
                raise ValueError("Conflicting report for existing GitHub run")

            if existing["status"] != status:
                raise ValueError("Existing evaluation status mismatch")

            evaluation_id = existing["id"]

            if inserted is not None:
                for alert in report["alerts"]:
                    connection.execute(
                        text(
                            """
                            INSERT INTO public.monitoring_alerts (
                                evaluation_id,
                                rule_id,
                                severity,
                                model_version,
                                metric,
                                observed_value,
                                threshold,
                                message,
                                triggered_at
                            )
                            VALUES (
                                :evaluation_id,
                                :rule_id,
                                :severity,
                                :model_version,
                                :metric,
                                :observed_value,
                                :threshold,
                                :message,
                                :triggered_at
                            )
                            """
                        ),
                        {
                            "evaluation_id": evaluation_id,
                            "rule_id": alert["rule_id"],
                            "severity": alert["severity"],
                            "model_version": alert["model_version"],
                            "metric": alert["metric"],
                            "observed_value": alert["observed_value"],
                            "threshold": alert["threshold"],
                            "message": alert["message"],
                            "triggered_at": alert["timestamp"],
                        },
                    )

        return {
            "evaluation_id": evaluation_id,
            "github_run_id": run_id,
            "status": status,
            "alert_count": len(report["alerts"]),
            "evaluated_rules": evaluated,
            "skipped_rules": skipped,
            "inserted": inserted is not None,
        }

    finally:
        engine.dispose()
