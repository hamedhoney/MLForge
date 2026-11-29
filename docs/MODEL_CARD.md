# MLForge Model Card — v0.4.4

## Model details

| Field | Value |
|---|---|
| Task | Binary customer churn prediction |
| Algorithm | XGBoost |
| Production version | `v0.4.4` |
| Features | 19 |
| Decision threshold | 0.25 |
| Serving | FastAPI on Render |

## Intended use

Demonstration of ML training, inference, governance, observability, drift detection, and MLOps workflows on public telecommunications churn data.

## Out-of-scope use

Not validated for live business decisions, eligibility decisions, high-stakes individual decisions, or populations beyond the source data.

## Training data

IBM Telco Customer Churn dataset from Kaggle. Model inputs include service, billing, contract and account information. Data provenance is tracked by SHA-256.

## Evaluation

The pipeline produces ROC-AUC, PR-AUC, F1, recall, Brier score, log loss, and confidence intervals. Obtain exact v0.4.4 metrics from its published evaluation artifacts; do not substitute metrics from other versions or production inference counts.

## Calibration and explainability

Sigmoid calibration is used. SHAP artifacts describe the underlying fitted estimator and should not be presented as exact decompositions of calibrated probabilities.

## Fairness considerations

Gender and senior-citizen status are present in the dataset. Subgroup sample sizes, error rates and calibration require evaluation before any fairness claims. No fairness certification is claimed.

## Monitoring and limitations

Telemetry includes model version, latency, prediction and probability. Fixed-bin feature histograms support drift checks, but small sample sizes and absence of production ground-truth labels limit conclusions about real-world model performance.

## Governance

Release checks, quality gates, protected manual approval and deployment audit records are used for production promotion.
