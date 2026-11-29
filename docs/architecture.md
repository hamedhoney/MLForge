# MLForge System Architecture

## Purpose

MLForge separates data ingestion, training, model governance, serving, and monitoring into distinct cloud workflows. The system emphasizes reproducibility, auditable releases, and manual production authorization.

## Components

| Component | Responsibility |
|---|---|
| `mlforge.data.loader` | KaggleHub download, dataset validation, optional SHA-256 verification |
| `mlforge.train` and `mlforge.tune` | Training, Optuna optimization, calibration and evaluation |
| MLflow | Experiment parameters, metrics and artifacts |
| GitHub Releases | Versioned model artifacts, checksums and provenance |
| GitHub Actions | CI, quality gates, monitoring, promotion |
| FastAPI on Render | Schema-validated inference and monitoring endpoints |
| Neon PostgreSQL | Inference telemetry, deployment audits, feature histograms, monitoring and drift history |
| Streamlit | User-facing predictions and monitoring visualizations |

## Data flow

```mermaid
flowchart LR
    A[Dataset] --> B[Training]
    B --> C[Model artifacts]
    C --> D[Quality gate]
    D --> E[Release]
    E --> F[Manual approval]
    F --> G[FastAPI]
    G --> H[Neon]
    H --> I[Monitoring and drift]
    I --> J[Streamlit]
```

## Serving

FastAPI exposes `/health`, `/model/info`, `/predict`, and `/predict/batch`. `/health` includes `model_loaded`; HTTP 200 alone does not establish model readiness. Model versions are pinned in production rather than discovered dynamically at each startup.

## Monitoring

Prediction telemetry includes timestamp, model version, latency, probability and binary prediction. Selected features are binned into daily aggregate counts rather than stored as raw feature values. Scheduled workflows compare training-reference histograms with completed-UTC-day production histograms.

## Governance

The candidate model must pass release and quality checks, receive protected-environment manual approval, deploy to Render, and pass version/readiness verification. Deployment evidence is stored separately from inference telemetry.

## Design principles and limitations

Nonessential telemetry failures should not block successful inference. Training and production credentials are separate. Histogram counts represent inference observations, not unique customers. This is a demonstration architecture, not a validated high-availability or compliance-certified service.
