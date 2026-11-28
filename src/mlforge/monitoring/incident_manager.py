import argparse
import json
import os
import re
from pathlib import Path

from sqlalchemy import create_engine, text

MARKER = re.compile(
    r"<!-- mlforge-alert:(v\d+\.\d+\.\d+):"
    r"([a-z][a-z0-9_]{0,127}) -->"
)

ACK_LABEL = "mlforge:acknowledged"


def database_url() -> str:
    """Return the dedicated incident database connection."""
    url = os.environ.get("MLFORGE_INCIDENT_DATABASE_URL", "")

    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)

    if not url.startswith("postgresql+psycopg://"):
        raise RuntimeError("MLFORGE_INCIDENT_DATABASE_URL is required")

    return url


def validate_event(payload: dict, repository: str) -> dict:
    """Validate a GitHub issue event before storing it."""
    if payload.get("repository", {}).get("full_name") != repository:
        raise ValueError("Repository mismatch")

    issue = payload.get("issue")
    if not isinstance(issue, dict):
        raise ValueError("Missing issue")

    if issue.get("pull_request"):
        raise ValueError("Pull requests are not incidents")

    creator = issue.get("user", {}).get("login")
    if creator != "github-actions[bot]":
        raise ValueError("Issue was not created by GitHub Actions")

    match = MARKER.search(issue.get("body") or "")
    if match is None:
        raise ValueError("Missing MLForge incident marker")

    number = issue.get("number")
    if type(number) is not int or number <= 0:
        raise ValueError("Invalid issue number")

    expected_url = f"https://github.com/{repository}/issues/{number}"
    if issue.get("html_url") != expected_url:
        raise ValueError("Unexpected issue URL")

    action = payload.get("action")
    if action not in {"opened", "closed", "reopened", "labeled", "unlabeled"}:
        raise ValueError("Unsupported issue event")

    labels = {
        label.get("name")
        for label in issue.get("labels", [])
        if isinstance(label, dict)
    }

    if issue.get("state") == "closed":
        status = "resolved"
    elif ACK_LABEL in labels:
        status = "acknowledged"
    else:
        status = "open"

    actor = payload.get("sender", {}).get("login")
    if not isinstance(actor, str) or not actor:
        raise ValueError("Missing event actor")

    return {
        "number": number,
        "url": expected_url,
        "version": match.group(1),
        "rule": match.group(2),
        "status": status,
        "action": action,
        "actor": actor,
    }


def process_event(
    *,
    payload: dict,
    repository: str,
    delivery_id: str,
    url: str | None = None,
) -> dict:
    """Persist an idempotent incident transition."""
    if not re.fullmatch(r"[0-9a-fA-F-]{8,128}", delivery_id):
        raise ValueError("Invalid delivery identifier")

    event = validate_event(payload, repository)

    engine = create_engine(
        url or database_url(),
        pool_pre_ping=True,
    )

    try:
        with engine.begin() as connection:
            # Serialize updates for the same issue, including
            # the first insert, across concurrent workflow runs.
            connection.execute(
                text(
                    """
                    SELECT pg_advisory_xact_lock(
                        hashtextextended(:issue_key, 0)
                    )
                    """
                ),
                {"issue_key": f"{repository}:{event['number']}"},
            )

            duplicate = connection.execute(
                text(
                    """
                    SELECT 1
                    FROM public.monitoring_incident_events
                    WHERE github_delivery_id = :delivery
                    """
                ),
                {"delivery": delivery_id},
            ).scalar_one_or_none()

            if duplicate is not None:
                return {
                    "outcome": "already_processed",
                    "issue": event["number"],
                }

            existing = (
                connection.execute(
                    text(
                        """
                    SELECT *
                    FROM public.monitoring_incidents
                    WHERE github_issue_number = :number
                    FOR UPDATE
                    """
                    ),
                    {"number": event["number"]},
                )
                .mappings()
                .first()
            )

            if existing is not None and (
                existing["model_version"] != event["version"]
                or existing["rule_id"] != event["rule"]
                or existing["github_issue_url"] != event["url"]
            ):
                raise ValueError("Incident identity mismatch")

            previous = existing["status"] if existing else None

            if existing is None:
                incident_id = connection.execute(
                    text(
                        """
                        INSERT INTO public.monitoring_incidents (
                            github_issue_number,
                            github_issue_url,
                            model_version,
                            rule_id,
                            status
                        )
                        VALUES (
                            :number, :url, :version, :rule, :status
                        )
                        RETURNING id
                        """
                    ),
                    event,
                ).scalar_one()
            else:
                incident_id = existing["id"]

            # A closed incident must not be reopened by an
            # out-of-order label event.
            if (
                existing is not None
                and previous == "resolved"
                and event["action"] not in {"reopened", "closed"}
            ):
                status = "resolved"
            else:
                status = event["status"]

            if existing is not None and previous != status:
                connection.execute(
                    text(
                        """
                        UPDATE public.monitoring_incidents
                        SET status = :status,
                            acknowledged_by = CASE
                                WHEN :status = 'acknowledged'
                                THEN :actor
                                ELSE NULL
                            END,
                            acknowledged_at = CASE
                                WHEN :status = 'acknowledged'
                                THEN NOW()
                                ELSE NULL
                            END,
                            resolved_by = CASE
                                WHEN :status = 'resolved'
                                THEN :actor
                                ELSE NULL
                            END,
                            resolved_at = CASE
                                WHEN :status = 'resolved'
                                THEN NOW()
                                ELSE NULL
                            END,
                            updated_at = NOW()
                        WHERE id = :id
                        """
                    ),
                    {
                        "status": status,
                        "actor": event["actor"],
                        "id": incident_id,
                    },
                )

            connection.execute(
                text(
                    """
                    INSERT INTO public.monitoring_incident_events (
                        incident_id,
                        github_delivery_id,
                        event_type,
                        previous_status,
                        new_status,
                        actor
                    )
                    VALUES (
                        :id, :delivery, :action,
                        :previous, :status, :actor
                    )
                    """
                ),
                {
                    "id": incident_id,
                    "delivery": delivery_id,
                    "action": event["action"],
                    "previous": previous,
                    "status": status,
                    "actor": event["actor"],
                },
            )

        return {
            "outcome": "recorded",
            "issue": event["number"],
            "previous_status": previous,
            "status": status,
        }
    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", type=Path, required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--delivery-id", required=True)
    args = parser.parse_args()

    payload = json.loads(args.event.read_text(encoding="utf-8"))

    result = process_event(
        payload=payload,
        repository=args.repository,
        delivery_id=args.delivery_id,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
