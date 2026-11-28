from sqlalchemy import create_engine, text


class DeploymentHistoryReader:
    """Retrieve deployment audits and lifecycle events."""

    def __init__(self, database_url: str):
        self.engine = create_engine(
            database_url,
            pool_pre_ping=True,
            pool_recycle=300,
        )

    def exists(self, github_run_id: int) -> bool:
        """Check whether a deployment audit exists."""
        if type(github_run_id) is not int or github_run_id <= 0:
            raise ValueError("Invalid GitHub run ID")

        query = text(
            """
            SELECT EXISTS (
                SELECT 1
                FROM public.model_deployment_audit
                WHERE github_run_id = :run_id
            )
            """
        )

        with self.engine.connect() as connection:
            return bool(
                connection.execute(
                    query,
                    {"run_id": github_run_id},
                ).scalar_one()
            )

    def history(self, limit: int = 50) -> list[dict]:
        """Return deployments with historical metadata."""
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")

        query = text(
            """
            SELECT
                id,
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
                deployed_at,
                backfilled_at,
                evidence_verified_at,
                created_at,
                updated_at
            FROM public.model_deployment_audit
            ORDER BY created_at DESC, id DESC
            LIMIT :limit
            """
        )

        with self.engine.connect() as connection:
            rows = (
                connection.execute(
                    query,
                    {"limit": limit},
                )
                .mappings()
                .all()
            )

        result = []

        for row in rows:
            item = dict(row)

            for field in (
                "deployed_at",
                "backfilled_at",
                "evidence_verified_at",
                "created_at",
                "updated_at",
            ):
                value = item.get(field)
                item[field] = value.isoformat() if value is not None else None

            result.append(item)

        return result

    def events(self, github_run_id: int) -> list[dict]:
        """Return recorded lifecycle events for a deployment."""
        if type(github_run_id) is not int or github_run_id <= 0:
            raise ValueError("Invalid GitHub run ID")

        query = text(
            """
            SELECT
                e.id,
                e.status,
                e.render_deployment_id,
                e.timestamp
            FROM public.model_deployment_audit_events AS e
            JOIN public.model_deployment_audit AS a
                ON a.id = e.audit_id
            WHERE a.github_run_id = :run_id
            ORDER BY e.id ASC
            """
        )

        with self.engine.connect() as connection:
            rows = (
                connection.execute(
                    query,
                    {"run_id": github_run_id},
                )
                .mappings()
                .all()
            )

        return [
            {
                "id": row["id"],
                "status": row["status"],
                "render_deployment_id": row["render_deployment_id"],
                "timestamp": row["timestamp"].isoformat(),
            }
            for row in rows
        ]

    def close(self) -> None:
        """Dispose database connections."""
        self.engine.dispose()
