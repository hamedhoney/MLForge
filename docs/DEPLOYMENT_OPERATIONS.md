# MLForge Deployment and Operations

## Infrastructure

| Service | Purpose |
|---|---|
| GitHub | Source control, CI/CD and model releases |
| Render | Production FastAPI |
| Neon PostgreSQL | Persistent telemetry, audits and drift history |
| Streamlit Community Cloud | Dashboard |

## Endpoints

- API: https://mlforge-api-xhej.onrender.com
- Model info: https://mlforge-api-xhej.onrender.com/model/info
- Health: https://mlforge-api-xhej.onrender.com/health
- Dashboard: https://mlforge-new.streamlit.app/

## Promotion procedure

1. Verify candidate release assets, checksums and provenance.
2. Confirm quality-gate evidence and production champion baseline.
3. Request and receive approval in the protected `production` GitHub environment.
4. Deploy through the governed promotion workflow.
5. Verify `/health` reports `model_loaded: true` and `/model/info` reports the intended version.
6. Confirm deployment audit records and rollback status.

## Configuration

Typical settings include `MLFORGE_MODEL_VERSION`, `MLFORGE_MODEL_DIR`, `DATABASE_URL`, and `MLFORGE_MONITORING_TOKEN`. GitHub Actions uses separate deployment and monitoring secrets. Never commit credentials.

## Database migrations

Apply relevant Neon migrations before deploying code that reads new tables. The inference role requires only the minimum permissions needed for telemetry writes and monitoring reads. Migration privileges should not be granted to the inference role.

## Monitoring and incident response

Scheduled checks should distinguish alerting, healthy and insufficient-data states. For an incident, inspect Actions logs, Render logs, model readiness/version, Neon telemetry and deployment audit evidence. Record findings before a governed rollback.

## Rollback

Use the established audited promotion/rollback workflow. Preserve manual production approval; do not silently edit the model version outside the governed process.

## Operational caveats

The project has not established a measured high-availability SLO, certified recovery-time objective, or production-scale capacity. Database and GitHub outages may affect monitoring independently of inference.
