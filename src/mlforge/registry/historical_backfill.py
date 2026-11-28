import argparse
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import create_engine, text

VERSION = re.compile(r"v\d+\.\d+\.\d+\Z")
SHA = re.compile(r"[0-9a-fA-F]{40}\Z")
DEPLOY = re.compile(r"dep-[A-Za-z0-9-]+\Z")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok: bool, message: str):
    if not ok:
        raise ValueError(message)


def verify(
    run_id: int,
    version: str,
    manifest: dict,
    run: dict,
    approvals: list,
    logs: str,
    repository: str,
) -> dict:
    require(
        run_id > 0 and bool(VERSION.fullmatch(version)),
        "Invalid run or version",
    )
    require(
        re.fullmatch(
            r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",
            repository,
        )
        is not None,
        "Invalid repository",
    )
    require(
        manifest.get("release_version") == version,
        "Release mismatch",
    )
    require(
        manifest.get("promotion", {}).get("quality_gate_passed") is True,
        "Quality gate not passed",
    )

    champion = manifest["promotion"]["champion_version"]
    commit = manifest["training_git_commit"]
    quality_id = int(manifest["quality_gate_run_id"])

    require(bool(VERSION.fullmatch(champion)), "Invalid champion")
    require(
        bool(SHA.fullmatch(commit)) and quality_id > 0,
        "Invalid provenance",
    )
    require(
        run.get("conclusion") == "success",
        "Promotion run unsuccessful",
    )
    require(
        run.get("workflowName") == "MLForge - Promote Model",
        "Wrong workflow",
    )
    require(
        run.get("event") == "workflow_dispatch" and run.get("headBranch") == "main",
        "Wrong workflow trigger",
    )
    require(isinstance(approvals, list), "Invalid approvals")

    reviewers = [
        approval["user"]["login"]
        for approval in approvals
        if isinstance(approval, dict)
        and approval.get("state") == "approved"
        and isinstance(approval.get("user"), dict)
        and approval["user"].get("login")
        and any(
            isinstance(environment, dict) and environment.get("name") == "production"
            for environment in approval.get("environments", [])
        )
    ]

    require(
        len(set(reviewers)) == 1,
        "Cannot establish unique production reviewer",
    )

    success = [
        line
        for line in logs.splitlines()
        if re.search(
            r"SUCCESS: production model verified:\s*" + re.escape(version) + r"\s*$",
            line,
        )
    ]

    require(
        bool(success),
        "No matching deployment verification log",
    )

    deployment_ids = set(
        re.findall(
            r"Verified deployment ID:\s*(dep-[A-Za-z0-9-]+)",
            logs,
        )
    )

    require(
        len(deployment_ids) == 1,
        "Missing or ambiguous Render deployment ID",
    )

    deployment_id = deployment_ids.pop()

    require(
        bool(DEPLOY.fullmatch(deployment_id)),
        "Invalid Render deployment ID",
    )

    return {
        "github_run_id": run_id,
        "model_version": version,
        "previous_version": champion,
        "training_commit": commit.lower(),
        "quality_gate_run_id": quality_id,
        "approved_by": reviewers[0],
        "render_deployment_id": deployment_id,
        "status": "verified",
        "record_source": "historical_backfill",
        "source_url": (f"https://github.com/{repository}/actions/runs/{run_id}"),
    }


def database_url() -> str:
    url = os.environ.get("MLFORGE_AUDIT_DATABASE_URL", "")

    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url.removeprefix("postgresql://")

    require(
        url.startswith("postgresql+psycopg://"),
        "Missing PostgreSQL audit URL",
    )

    return url


def write(record: dict) -> str:
    """Insert once and reject conflicting historical evidence."""
    engine = create_engine(
        database_url(),
        pool_pre_ping=True,
    )

    try:
        with engine.begin() as connection:
            inserted = connection.execute(
                text(
                    """
                    INSERT INTO public.model_deployment_audit (
                        github_run_id,
                        model_version,
                        previous_version,
                        training_commit,
                        quality_gate_run_id,
                        approved_by,
                        render_deployment_id,
                        status,
                        record_source,
                        source_url,
                        backfilled_at,
                        evidence_verified_at
                    )
                    VALUES (
                        :github_run_id,
                        :model_version,
                        :previous_version,
                        :training_commit,
                        :quality_gate_run_id,
                        :approved_by,
                        :render_deployment_id,
                        :status,
                        :record_source,
                        :source_url,
                        :backfilled_at,
                        :evidence_verified_at
                    )
                    ON CONFLICT (github_run_id) DO NOTHING
                    RETURNING id
                    """
                ),
                {
                    **record,
                    "backfilled_at": datetime.now(UTC),
                    "evidence_verified_at": datetime.now(UTC),
                },
            ).scalar_one_or_none()

            existing = (
                connection.execute(
                    text(
                        """
                    SELECT
                        github_run_id,
                        model_version,
                        previous_version,
                        training_commit,
                        quality_gate_run_id,
                        approved_by,
                        render_deployment_id,
                        status,
                        record_source,
                        source_url
                    FROM public.model_deployment_audit
                    WHERE github_run_id = :run_id
                    """
                    ),
                    {"run_id": record["github_run_id"]},
                )
                .mappings()
                .one()
            )

            require(
                all(existing[key] == value for key, value in record.items()),
                "Conflicting historical audit record",
            )

            return "inserted" if inserted is not None else "already_exists"
    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MLForge historical deployment backfill"
    )

    parser.add_argument(
        "--run-id",
        required=True,
        type=int,
    )
    parser.add_argument(
        "--version",
        required=True,
    )
    parser.add_argument(
        "--repository",
        required=True,
    )
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--run-json",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--approvals",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--logs",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--write",
        action="store_true",
    )

    args = parser.parse_args()

    record = verify(
        run_id=args.run_id,
        version=args.version,
        manifest=load(args.manifest),
        run=load(args.run_json),
        approvals=load(args.approvals),
        logs=args.logs.read_text(
            encoding="utf-8",
            errors="replace",
        ),
        repository=args.repository,
    )

    outcome = write(record) if args.write else "preview_only"

    print(
        json.dumps(
            {
                "outcome": outcome,
                "record": record,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
