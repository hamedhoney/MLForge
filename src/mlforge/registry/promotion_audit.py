import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from mlforge.registry.deployment_audit import DeploymentAuditStore
from mlforge.registry.deployment_audit_cli import database_url


@dataclass(frozen=True)
class PromotionIdentity:
    """Immutable identity of a model promotion."""

    run_id: int
    version: str
    previous_version: str
    training_commit: str
    quality_run_id: int
    approved_by: str


def get_approved_reviewer(
    *,
    repository: str,
    run_id: int,
    token: str,
) -> str:
    """Retrieve a reviewer who approved the production deployment."""
    if not repository or run_id <= 0 or not token:
        raise ValueError("Invalid GitHub approval lookup")

    url = f"https://api.github.com/repos/{repository}/actions/runs/{run_id}/approvals"

    request = Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )

    try:
        with urlopen(request, timeout=30) as response:
            approvals = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"GitHub approval lookup failed: HTTP {exc.code}") from exc

    if not isinstance(approvals, list):
        raise RuntimeError("Unexpected GitHub approval response")

    reviewers = []

    for approval in approvals:
        if not isinstance(approval, dict):
            continue

        if approval.get("state") != "approved":
            continue

        environments = approval.get("environments", [])

        if not any(
            isinstance(environment, dict) and environment.get("name") == "production"
            for environment in environments
        ):
            continue

        user = approval.get("user") or {}
        login = user.get("login")

        if isinstance(login, str) and login:
            reviewers.append(login)

    if not reviewers:
        raise RuntimeError("No verified production environment approval found")

    return reviewers[-1]


def read_release_identity(
    manifest_path: Path,
    *,
    run_id: int,
    approved_by: str,
) -> PromotionIdentity:
    """Read the published model's immutable provenance."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    return PromotionIdentity(
        run_id=run_id,
        version=manifest["release_version"],
        previous_version=manifest["promotion"]["champion_version"],
        training_commit=manifest["training_git_commit"],
        quality_run_id=int(manifest["quality_gate_run_id"]),
        approved_by=approved_by,
    )


def start_audit(
    store: DeploymentAuditStore,
    identity: PromotionIdentity,
) -> int:
    """Create an approved promotion audit."""
    return store.start(
        github_run_id=identity.run_id,
        model_version=identity.version,
        previous_version=identity.previous_version,
        training_commit=identity.training_commit,
        quality_gate_run_id=identity.quality_run_id,
        approved_by=identity.approved_by,
    )


def record_audit(
    store: DeploymentAuditStore,
    *,
    run_id: int,
    status: str,
    deployment_id: str | None = None,
    rollback_authorized: bool = False,
) -> int:
    """Record a validated lifecycle transition."""
    return store.record(
        github_run_id=run_id,
        status=status,
        render_deployment_id=deployment_id,
        rollback_authorized=rollback_authorized,
    )


def main() -> int:
    """Execute an audit operation from GitHub Actions."""
    import argparse

    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    start = commands.add_parser("start")
    start.add_argument("--manifest", type=Path, required=True)
    start.add_argument("--run-id", type=int, required=True)

    record = commands.add_parser("record")
    record.add_argument("--run-id", type=int, required=True)
    record.add_argument("--status", required=True)
    record.add_argument("--deployment-id")
    record.add_argument(
        "--rollback-authorized",
        action="store_true",
    )

    args = parser.parse_args()

    if args.command == "start":
        reviewer = get_approved_reviewer(
            repository=os.environ["GITHUB_REPOSITORY"],
            run_id=args.run_id,
            token=os.environ["GH_TOKEN"],
        )

        identity = read_release_identity(
            args.manifest,
            run_id=args.run_id,
            approved_by=reviewer,
        )

    store = DeploymentAuditStore(database_url())

    try:
        if args.command == "start":
            audit_id = start_audit(store, identity)
            status = "approved"
        else:
            audit_id = record_audit(
                store,
                run_id=args.run_id,
                status=args.status,
                deployment_id=args.deployment_id,
                rollback_authorized=args.rollback_authorized,
            )
            status = args.status

        print(
            json.dumps(
                {
                    "audit_id": audit_id,
                    "status": status,
                }
            )
        )
        return 0

    except Exception as exc:
        print(
            f"Audit operation failed: {type(exc).__name__}",
            file=sys.stderr,
        )
        return 1

    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
