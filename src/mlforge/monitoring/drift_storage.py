import hashlib
import json
import math
import os
import re
from datetime import datetime
from pathlib import Path

from sqlalchemy import create_engine, text

STATUSES = {"stable", "warning", "critical", "insufficient_data"}
METHODS = {"psi", "js"}
VERSION_RE = re.compile(r"v\d+\.\d+\.\d+\Z")
SHA_RE = re.compile(r"[0-9a-fA-F]{64}\Z")


def validate_report(report: dict) -> None:
    """Reject malformed or internally inconsistent drift evidence."""
    if not isinstance(report, dict):
        raise ValueError("Invalid drift report")

    if not VERSION_RE.fullmatch(report["model_version"]):
        raise ValueError("Invalid model version")

    if not SHA_RE.fullmatch(report["dataset_sha256"]):
        raise ValueError("Invalid dataset checksum")

    if not isinstance(report.get("reference_id"), str):
        raise ValueError("Invalid reference identifier")

    if not report["reference_id"] or len(report["reference_id"]) > 128:
        raise ValueError("Invalid reference identifier")

    start = datetime.fromisoformat(report["window_start"]).date()
    end = datetime.fromisoformat(report["window_end_exclusive"]).date()

    if start >= end:
        raise ValueError("Invalid observation window")

    evaluated_at = datetime.fromisoformat(report["evaluated_at"].replace("Z", "+00:00"))

    if evaluated_at.utcoffset() is None:
        raise ValueError("Evaluation timestamp must include timezone")

    for key in ("reference_sample_count", "production_sample_count"):
        value = report[key]
        if type(value) is not int or value < 0:
            raise ValueError(f"Invalid {key}")

    results = report["results"]

    if not isinstance(results, list) or not results:
        raise ValueError("Missing feature results")

    if report["feature_count"] != len(results):
        raise ValueError("Feature count mismatch")

    names = set()
    counts = {status: 0 for status in STATUSES}

    for item in results:
        name = item["feature"]

        if not isinstance(name, str) or not name or len(name) > 128:
            raise ValueError("Invalid feature name")

        if name in names:
            raise ValueError("Duplicate feature result")

        names.add(name)

        if item["method"] not in METHODS:
            raise ValueError("Unsupported drift method")

        status = item["status"]

        if status not in STATUSES:
            raise ValueError("Invalid drift status")

        counts[status] += 1

        for key in ("reference_count", "current_count"):
            value = item[key]
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid {key}")

        if item["reference_count"] != report["reference_sample_count"]:
            raise ValueError("Reference sample count mismatch")

        if item["current_count"] != report["production_sample_count"]:
            raise ValueError("Production sample count mismatch")

        score = item["score"]

        if status == "insufficient_data":
            if score is not None:
                raise ValueError("Insufficient-data score must be null")
        elif (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or score < 0
        ):
            raise ValueError("Invalid drift score")

        warning = item["warning_threshold"]
        critical = item["critical_threshold"]

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in (warning, critical)
        ):
            raise ValueError("Invalid thresholds")

        if not 0 <= warning < critical:
            raise ValueError("Invalid threshold ordering")

        if score is not None:
            expected = (
                "critical"
                if score > critical
                else "warning"
                if score > warning
                else "stable"
            )
            if status != expected:
                raise ValueError("Drift severity mismatch")

    for status, key in (
        ("critical", "critical_count"),
        ("warning", "warning_count"),
        ("insufficient_data", "insufficient_data_count"),
    ):
        if report[key] != counts[status]:
            raise ValueError(f"{key} mismatch")

    expected_status = next(
        (
            status
            for status in (
                "critical",
                "warning",
                "insufficient_data",
            )
            if counts[status]
        ),
        "stable",
    )

    if report["overall_status"] != expected_status:
        raise ValueError("Overall drift status mismatch")


def get_database_url() -> str:
    """Use the existing read/write monitoring database credential."""
    url = os.getenv("MLFORGE_AUDIT_DATABASE_URL", "")

    if url.startswith("postgresql://"):
        url = url.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1,
        )

    if not url.startswith("postgresql+psycopg://"):
        raise RuntimeError("PostgreSQL monitoring URL required")

    return url


def persist_drift_report(
    *,
    github_run_id: int,
    report_path: Path,
    database_url: str | None = None,
) -> dict:
    """Insert one evaluation and its feature results atomically."""
    if type(github_run_id) is not int or github_run_id <= 0:
        raise ValueError("Invalid GitHub run ID")

    raw = report_path.read_bytes()
    report = json.loads(raw)
    validate_report(report)

    digest = hashlib.sha256(raw).hexdigest()

    engine = create_engine(
        database_url or get_database_url(),
        pool_pre_ping=True,
    )

    try:
        with engine.begin() as connection:
            inserted = connection.execute(
                text(
                    """
                    INSERT INTO public.feature_drift_evaluations (
                        github_run_id,
                        model_version,
                        reference_id,
                        dataset_sha256,
                        window_start,
                        window_end_exclusive,
                        evaluated_at,
                        reference_sample_count,
                        production_sample_count,
                        overall_status,
                        critical_count,
                        warning_count,
                        insufficient_data_count,
                        report_sha256
                    )
                    VALUES (
                        :run_id, :version, :reference_id,
                        :dataset_sha256, :start_day, :end_day,
                        :evaluated_at, :reference_count,
                        :production_count, :status,
                        :critical, :warning, :insufficient,
                        :digest
                    )
                    ON CONFLICT (github_run_id) DO NOTHING
                    RETURNING id
                    """
                ),
                {
                    "run_id": github_run_id,
                    "version": report["model_version"],
                    "reference_id": report["reference_id"],
                    "dataset_sha256": report["dataset_sha256"],
                    "start_day": report["window_start"],
                    "end_day": report["window_end_exclusive"],
                    "evaluated_at": report["evaluated_at"],
                    "reference_count": report["reference_sample_count"],
                    "production_count": report["production_sample_count"],
                    "status": report["overall_status"],
                    "critical": report["critical_count"],
                    "warning": report["warning_count"],
                    "insufficient": report["insufficient_data_count"],
                    "digest": digest,
                },
            ).scalar_one_or_none()

            existing = (
                connection.execute(
                    text(
                        """
                    SELECT id, report_sha256
                    FROM public.feature_drift_evaluations
                    WHERE github_run_id = :run_id
                    """
                    ),
                    {"run_id": github_run_id},
                )
                .mappings()
                .one()
            )

            if existing["report_sha256"] != digest:
                raise ValueError("Conflicting drift report for run")

            evaluation_id = existing["id"]

            if inserted is not None:
                statement = text(
                    """
                    INSERT INTO public.feature_drift_results (
                        evaluation_id, feature_name, method,
                        status, score, reference_count,
                        current_count, warning_threshold,
                        critical_threshold
                    )
                    VALUES (
                        :evaluation_id, :feature, :method,
                        :status, :score, :reference_count,
                        :current_count, :warning, :critical
                    )
                    """
                )

                for item in report["results"]:
                    connection.execute(
                        statement,
                        {
                            "evaluation_id": evaluation_id,
                            "feature": item["feature"],
                            "method": item["method"],
                            "status": item["status"],
                            "score": item["score"],
                            "reference_count": item["reference_count"],
                            "current_count": item["current_count"],
                            "warning": item["warning_threshold"],
                            "critical": item["critical_threshold"],
                        },
                    )

        return {
            "github_run_id": github_run_id,
            "evaluation_id": evaluation_id,
            "status": report["overall_status"],
            "inserted": inserted is not None,
            "feature_count": len(report["results"]),
        }
    finally:
        engine.dispose()
