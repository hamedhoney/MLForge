import argparse
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import create_engine, text

VERSION_RE = re.compile(r"^v\d+\.\d+\.\d+$")
COMMIT_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def database_url() -> str:
    url = os.environ["MLFORGE_AUDIT_DATABASE_URL"]

    if url.startswith("postgresql://"):
        url = url.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1,
        )

    require(
        url.startswith("postgresql+psycopg://"),
        "PostgreSQL with psycopg is required",
    )
    return url


def backfill(
    *,
    run_id: int,
    manifest: dict,
    run: dict,
    dry_run: bool = True,
) -> dict:
    """Validate and optionally insert a historical deployment."""
    require(run_id > 0, "Invalid GitHub run ID")

    version = manifest["release_version"]
    previous = manifest["promotion"]["champion_version"]
    commit = manifest["training_git_commit"]
    quality_run_id = int(manifest["quality_gate_run_id"])

    require(bool(VERSION_RE.fullmatch(version)), "Invalid version")
    require(bool(VERSION_RE.fullmatch(previous)), "Invalid champion")
    require(bool(COMMIT_RE.fullmatch(commit)), "Invalid commit")

    require(run["conclusion"] == "success", "Run was not successful")
    require(
        run["workflowName"] == "MLForge - Promote Model",
        "Unexpected promotion workflow",
    )
    require(
        run["event"] == "workflow_dispatch",
        "Unexpected workflow trigger",
    )

    require(
        run.get("headBranch") == "main",
        "Promotion did not run on main",
    )

    source_url = f"https://github.com/hamedhoney/MLForge/actions/runs/{run_id}"

    record = {
        "github_run_id": run_id,
        "model_version": version,
        "previous_version": previous,
        "training_commit": commit.lower(),
        "quality_gate_run_id": quality_run_id,
        "status": "verified",
        "record_source": "historical_backfill",
        "source_url": source_url,
    }

    if dry_run:
        return {"dry_run": True, "record": record}

    engine = create_engine(
        database_url(),
        pool_pre_ping=True,
    )

    try:
        with engine.begin() as connection:
            existing = (
                connection.execute(
                    text("""
                    SELECT
                        model_version,
                        previous_version,
                        training_commit,
                        quality_gate_run_id,
                        status,
                        record_source
                    FROM public.model_deployment_audit
                    WHERE github_run_id = :run_id
                """),
                    {"run_id": run_id},
                )
                .mappings()
                .first()
            )

            if existing is not None:
                require(
                    all(
                        existing[key] == record[key]
                        for key in (
                            "model_version",
                            "previous_version",
                            "training_commit",
                            "quality_gate_run_id",
                            "status",
                            "record_source",
                        )
                    ),
                    "Existing record conflicts with backfill",
                )
                return {
                    "dry_run": False,
                    "already_exists": True,
                    "record": record,
                }

            connection.execute(
                text("""
                    INSERT INTO public.model_deployment_audit (
                        github_run_id,
                        model_version,
                        previous_version,
                        training_commit,
                        quality_gate_run_id,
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
                        :status,
                        :record_source,
                        :source_url,
                        :backfilled_at,
                        :evidence_verified_at
                    )
                    ON CONFLICT (github_run_id) DO NOTHING
                """),
                {
                    **record,
                    "backfilled_at": datetime.now(UTC),
                    "evidence_verified_at": datetime.now(UTC),
                },
            )

        return {
            "dry_run": False,
            "record": record,
        }

    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-json", type=Path, required=True)
    parser.add_argument("--write", action="store_true")

    args = parser.parse_args()

    result = backfill(
        run_id=args.run_id,
        manifest=load_json(args.manifest),
        run=load_json(args.run_json),
        dry_run=not args.write,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
