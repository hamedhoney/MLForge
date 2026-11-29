# MLForge — MLOps Engineering Case Study

## Challenge

A notebook can train a model but rarely answers how to reproduce it, verify its release, govern promotion, observe serving behavior, or investigate drift. MLForge addresses these operational engineering questions using customer churn prediction as the application.

## Solution

A cloud-first pipeline integrates KaggleHub, scikit-learn/XGBoost, Optuna, MLflow, GitHub Releases and Actions, FastAPI on Render, Neon PostgreSQL, and Streamlit.

## Key engineering decisions

- **Cloud-first execution:** GitHub Actions performs training and testing without requiring local OpenMP setup.
- **Reproducible data lineage:** Dataset checksums and training metadata link releases to source data.
- **Governed promotion:** Passing a quality gate does not bypass manual production approval.
- **Persistent observability:** Inference and deployment evidence is stored in Neon.
- **Complementary drift methods:** KS/chi-square with FDR correction and fixed-bin PSI/JS methods.
- **Sparse-data safeguards:** Low sample coverage is labeled `insufficient_data`, not healthy.

## Verified milestones

- Production XGBoost model `v0.4.4`, threshold `0.25`, 19 features.
- Operational Render inference API and Streamlit dashboards.
- Historical deployment backfill verified in Neon.
- Production feature histogram collection for six features.
- Reproducible training-reference histogram with 5,634 samples.
- Feature Drift dashboard retrieving GitHub Actions artifacts.

## Problems solved

- GitHub release API rate limits during model initialization.
- Historical deployment evidence verification and idempotent auditing.
- SQLite/PostgreSQL differences in isolated tests.
- Authenticated GitHub artifact downloads and redirect handling.
- Correct reporting of insufficient sample sizes in monitoring.

## Limitations and next steps

The public dataset and sparse production traffic limit real-world claims. No production ground-truth outcomes are available. Future work includes updated labeled data, automated retraining recommendations, paired champion–challenger evaluation, advanced fairness analysis, load testing, and reliability SLOs.

## Skills demonstrated

Python, model development, statistical evaluation, API design, SQL, experiment tracking, CI/CD, cloud deployment, model governance, observability, and incident investigation.
