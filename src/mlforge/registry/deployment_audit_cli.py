import argparse
import json
import os

from mlforge.registry.deployment_audit import DeploymentAuditStore


def database_url() -> str:
    """Return the configured audit database connection."""
    url = os.environ.get("MLFORGE_AUDIT_DATABASE_URL")

    if not url:
        raise RuntimeError("MLFORGE_AUDIT_DATABASE_URL is not configured")

    if url.startswith("postgresql://"):
        url = url.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1,
        )

    if not url.startswith("postgresql+psycopg://"):
        raise ValueError("Audit database must use PostgreSQL with psycopg")

    return url


def main() -> None:
    """Execute a deployment audit operation."""
    parser = argparse.ArgumentParser(description="MLForge deployment audit CLI")

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    start = subparsers.add_parser(
        "start",
        help="Create an approved deployment audit",
    )
    start.add_argument("--run-id", type=int, required=True)
    start.add_argument("--version", required=True)
    start.add_argument("--previous-version", required=True)
    start.add_argument("--training-commit", required=True)
    start.add_argument("--quality-run-id", type=int, required=True)
    start.add_argument("--approved-by", required=True)

    record = subparsers.add_parser(
        "record",
        help="Record a deployment transition",
    )
    record.add_argument("--run-id", type=int, required=True)
    record.add_argument(
        "--status",
        required=True,
        choices=[
            "deploying",
            "verified",
            "failed",
            "rollback_started",
            "rolled_back",
            "rollback_failed",
        ],
    )
    record.add_argument("--render-deployment-id")
    record.add_argument(
        "--rollback-authorized",
        action="store_true",
    )

    history = subparsers.add_parser(
        "history",
        help="Read recent deployment audits",
    )
    history.add_argument("--limit", type=int, default=20)

    args = parser.parse_args()

    store = DeploymentAuditStore(database_url())

    try:
        if args.command == "start":
            audit_id = store.start(
                github_run_id=args.run_id,
                model_version=args.version,
                previous_version=args.previous_version,
                training_commit=args.training_commit,
                quality_gate_run_id=args.quality_run_id,
                approved_by=args.approved_by,
            )
            result = {
                "audit_id": audit_id,
                "status": "approved",
            }

        elif args.command == "record":
            audit_id = store.record(
                github_run_id=args.run_id,
                status=args.status,
                render_deployment_id=args.render_deployment_id,
                rollback_authorized=args.rollback_authorized,
            )
            result = {
                "audit_id": audit_id,
                "status": args.status,
            }

        else:
            result = {
                "deployments": store.history(limit=args.limit),
            }

        print(json.dumps(result, indent=2))

    finally:
        store.close()


if __name__ == "__main__":
    main()
