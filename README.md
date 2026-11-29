# MLForge

### End-to-End MLOps Platform | Training, Deployment, Monitoring & Model Governance

[Live Dashboard](https://mlforge-new.streamlit.app/) ·
[Production API](https://mlforge-api-xhej.onrender.com/model/info) ·
[GitHub Actions](https://github.com/hamedhoney/MLForge/actions) ·
[Model Releases](https://github.com/hamedhoney/MLForge/releases)

MLForge is an end-to-end machine learning engineering project that demonstrates how to train, evaluate, release, deploy, monitor, and govern machine learning models using reproducible cloud workflows.

The project uses customer churn prediction as its application, but its primary focus is the **engineering infrastructure surrounding machine learning models**.

## Highlights

- Cloud-based model training with Python 3.12 and uv
- Optuna hyperparameter optimization and MLflow experiment tracking
- Calibrated XGBoost inference through FastAPI
- Versioned GitHub Releases with SHA-256 artifact verification
- Champion–challenger evaluation and model quality gates
- Human-approved production promotion to Render
- Persistent inference telemetry and deployment auditing in Neon PostgreSQL
- Scheduled monitoring and incident-management workflows
- Production feature histogram collection and statistical drift detection
- Interactive Streamlit dashboards
- GitHub Actions CI/CD with Ruff and pytest

## Architecture

```mermaid
flowchart TD
    A[Kaggle Dataset] --> B[Validation and Provenance]
    B --> C[Training and Optuna]
    C --> D[Calibration and Evaluation]
    D --> E[Quality Gate]
    E --> F[GitHub Model Release]
    F --> G[Manual Production Approval]
    G --> H[Render FastAPI]

    I[Streamlit Dashboard] --> H
    H --> J[Neon PostgreSQL]

    J --> K[Scheduled Monitoring]
    J --> L[Feature Drift Detection]

    K --> M[Monitoring Reports and Alerts]
    L --> N[Drift Reports]

    M --> O[GitHub Issues]
    N --> P[Drift Dashboard]
```

## Technology Stack

| Layer | Technologies |
|---|---|
| Language | Python 3.12 |
| Data | pandas, NumPy, KaggleHub |
| Machine learning | scikit-learn, XGBoost |
| Optimization | Optuna |
| Experiment tracking | MLflow |
| Explainability | SHAP |
| API | FastAPI, Pydantic |
| Frontend | Streamlit |
| Database | Neon PostgreSQL, SQLAlchemy |
| Deployment | Render, Docker |
| CI/CD | GitHub Actions |
| Quality | pytest, Ruff |
| Dependency management | uv |

## Dataset

MLForge uses the IBM Telco Customer Churn dataset.

- Source: [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- Records: 7,043
- Input features: 19
- Target: Customer churn
- Dataset integrity: SHA-256 verification

The training workflow uses a reproducible stratified train/test split. Preprocessing and model fitting are performed using scikit-learn pipelines.

## Model Training

The training pipeline includes:

1. Downloading and verifying the dataset.
2. Validating the input schema.
3. Creating stratified training and evaluation partitions.
4. Optimizing models with Optuna.
5. Calibrating predicted probabilities.
6. Optimizing the classification threshold.
7. Evaluating held-out performance.
8. Generating SHAP explanations.
9. Saving model artifacts and provenance.

Training runs in GitHub Actions.

## Production Model

The verified production release is:

| Property | Value |
|---|---|
| Model | XGBoost |
| Version | v0.4.4 |
| Decision threshold | 0.25 |
| Input features | 19 |
| Serving framework | FastAPI |
| Hosting | Render |

The production model version is independently verified through `/model/info`.

Model accuracy metrics should be taken from the corresponding published evaluation artifacts rather than inferred from production telemetry.

## Model Governance

MLForge uses a governed champion–challenger workflow.

```mermaid
flowchart TD
    A[Candidate Model] --> B[Release Verification]
    B --> C[Quality Gate]
    C --> D{Passed?}
    D -->|No| E[Reject Candidate]
    D -->|Yes| F[Production Approval]
    F --> G{Approved?}
    G -->|No| H[No Deployment]
    G -->|Yes| I[Render Deployment]
    I --> J[Production Verification]
    J --> K[Deployment Audit]
```

Production promotion requires manual approval through the protected GitHub environment.

The deployment audit records provenance, reviewer information, model versions, and Render deployment identifiers.

## Production Monitoring

MLForge records inference telemetry including:

- Model version
- Prediction latency
- Predicted churn probability
- Binary prediction
- UTC timestamp

Telemetry is persisted in Neon PostgreSQL.

The monitoring system also supports scheduled rule evaluation, insufficient-data reporting, and alert history.

Production monitoring metrics do not establish predictive accuracy without ground-truth outcomes.

## Feature Drift Detection

MLForge supports two complementary drift approaches.

**Statistical tests**
- Kolmogorov–Smirnov tests for numerical features
- Chi-square tests for categorical features
- Benjamini–Hochberg multiple-testing correction

**Histogram-based monitoring**
- Population Stability Index (PSI)
- Jensen–Shannon divergence
- Fixed feature bins
- Training-reference distributions
- Minimum sample requirements

Six production features are currently monitored using aggregated histograms.

Drift results are classified as:

- `stable`
- `warning`
- `critical`
- `insufficient_data`

Insufficient sample coverage is never interpreted as evidence of model stability.

## Dashboards

The Streamlit application includes:

| Dashboard | Purpose |
|---|---|
| Customer Churn Prediction | Interactive inference |
| Model Monitoring | Production inference statistics |
| Deployment History | Model promotion audit trail |
| Model Comparison | Cross-version telemetry comparison |
| Monitoring Alerts | Alert and evaluation history |
| Feature Drift | Reference-versus-production distributions |
| Drift History | Historical drift evaluations |

[Open the live application](https://mlforge-new.streamlit.app/)

## Cloud-First Development

MLForge is designed to support development without local model training.

To run cloud training:

1. Open GitHub Actions.
2. Select `MLForge - Cloud Training`.
3. Run the workflow.
4. Review the training results.
5. Download the generated evaluation artifacts.

Automated workflows handle testing, model evaluation, release verification, and monitoring.

## Local Development (Optional)

```bash
git clone https://github.com/hamedhoney/MLForge.git
cd MLForge
uv sync --locked
uv run --locked pytest -q
```

Local training is optional.

## Reproducibility

Reproducibility is supported through:

- Pinned Python version
- uv dependency lockfile
- Dataset SHA-256 verification
- Fixed training random seed
- Versioned model artifacts
- Recorded training provenance
- GitHub Actions execution history
- Model quality-gate evidence

Exact numerical reproducibility may still depend on operating system, library implementations, and hardware.

## Security and Governance

The platform uses:

- Protected production approval
- Authenticated monitoring endpoints
- GitHub Actions secrets
- Database roles
- Model artifact checksum verification
- Auditable deployment records

MLForge is an engineering demonstration, not a certified production security system.

## Current Limitations

- The training dataset is public and relatively small.
- Real production inference traffic is limited.
- Production ground-truth churn labels are unavailable.
- Feature drift monitoring requires sufficient observations.
- Feature histograms are aggregate counts, not unique-customer totals.
- Repeated inference requests may contribute repeated observations.
- Some historical model evaluations used different experimental splits.
- Full automated retraining and advanced reliability hardening remain future work.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [MLOps Lifecycle](docs/MLOPS_LIFECYCLE.md)
- [Model Card](docs/MODEL_CARD.md)
- [Deployment and Operations](docs/DEPLOYMENT_OPERATIONS.md)
- [Portfolio Case Study](docs/CASE_STUDY.md)

## License

MIT

---

MLForge is an educational and portfolio-oriented MLOps project demonstrating reproducible machine learning, production inference, monitoring, and governed model deployment.
