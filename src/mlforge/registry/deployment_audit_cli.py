import argparse
import json
import os

from sqlalchemy import text

from mlforge.registry.deployment_audit import DeploymentAuditStore


def database_url() -> str:
    """Return the configured PostgreSQL audit database URL."""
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


def check_permissions(store: DeploymentAuditStore) -> dict:
    """Check required audit privileges without modifying data."""
    statement = text(
        """
        SELECT
            current_user,
            has_table_privilege(
                current_user,
                'public.model_deployment_audit',
                'SELECT'
            ),
            has_table_privilege(
                current_user,
                'public.model_deployment_audit',
                'INSERT'
            ),
            has_table_privilege(
                current_user,
                'public.model_deployment_audit',
                'UPDATE'
            ),
            has_table_privilege(
                current_user,
                'public.model_deployment_audit_events',
                'SELECT'
            ),
            has_table_privilege(
                current_user,
                'public.model_deployment_audit_events',
                'INSERT'
            ),
            has_table_privilege(
                current_user,
                'public.inference_events',
                'SELECT'
            )
        """
    )

    with store.engine.connect() as connection:
        row = connection.execute(statement).one()

    required = {
        "audit_select": bool(row[1]),
        "audit_insert": bool(row[2]),
        "audit_update": bool(row[3]),
        "events_select": bool(row[4]),
        "events_insert": bool(row[5]),
    }

    if not all(required.values()):
        missing = [name for name, allowed in required.items() if not allowed]
        raise RuntimeError("Missing required audit privileges: " + ", ".join(missing))

    return {
        "status": "ready",
        "database_role": row[0],
        "required_permissions": required,
        "inference_read_access": bool(row[6]),
        "warning": ("Audit role can read inference telemetry" if row[6] else None),
    }


def build_parser() -> argparse.ArgumentParser:
    """Construct the deployment audit command parser."""
    parser = argparse.ArgumentParser(description="MLForge deployment audit CLI")

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    start = commands.add_parser(
        "start",
        help="Create an approved deployment audit",
    )
    start.add_argument(
        "--run-id",
        type=int,
        required=True,
    )
    start.add_argument(
        "--version",
        required=True,
    )
    start.add_argument(
        "--previous-version",
        required=True,
    )
    start.add_argument(
        "--training-commit",
        required=True,
    )
    start.add_argument(
        "--quality-run-id",
        type=int,
        required=True,
    )
    start.add_argument(
        "--approved-by",
        required=True,
    )

    record = commands.add_parser(
        "record",
        help="Record a deployment lifecycle transition",
    )
    record.add_argument(
        "--run-id",
        type=int,
        required=True,
    )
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
    record.add_argument(
        "--render-deployment-id",
    )
    record.add_argument(
        "--rollback-authorized",
        action="store_true",
    )

    history = commands.add_parser(
        "history",
        help="Read recent deployment audits",
    )
    history.add_argument(
        "--limit",
        type=int,
        default=20,
    )

    events = commands.add_parser(
        "events",
        help="Read lifecycle events for a GitHub run",
    )
    events.add_argument(
        "--run-id",
        type=int,
        required=True,
    )

    commands.add_parser(
        "check-permissions",
        help="Check audit database permissions",
    )

    return parser


def main() -> None:
    """Execute a deployment audit operation."""
    parser = build_parser()
    args = parser.parse_args()

    store = DeploymentAuditStore(database_url())

    try:
        if args.command == "check-permissions":
            result = check_permissions(store)

        elif args.command == "start":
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
                "github_run_id": args.run_id,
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
                "github_run_id": args.run_id,
                "status": args.status,
            }

        elif args.command == "events":
            result = {
                "github_run_id": args.run_id,
                "events": store.events(args.run_id),
            }

        elif args.command == "history":
            result = {
                "deployments": store.history(limit=args.limit),
            }

        else:
            parser.error("Unknown command")

        print(json.dumps(result, indent=2))

    finally:
        store.close()


if __name__ == "__main__":
    main()
