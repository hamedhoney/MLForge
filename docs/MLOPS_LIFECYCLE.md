# MLForge End-to-End MLOps Lifecycle

1. **Ingest**: Download the Kaggle Telco dataset and verify its SHA-256 checksum.
2. **Validate**: Check schema, target, customer identifiers and missing values.
3. **Split**: Reproducible stratified train/test partition.
4. **Optimize**: Optuna tunes candidate models using training data.
5. **Calibrate**: Sigmoid calibration with stratified cross-validation.
6. **Evaluate**: ROC-AUC, PR-AUC, F1, recall, Brier score, log loss and confidence intervals.
7. **Explain**: Generate SHAP artifacts for the fitted underlying estimator; do not misrepresent them as exact calibrated-probability explanations.
8. **Release**: Package artifacts with metadata, checksums and provenance.
9. **Gate**: Verify candidate evidence and compare with the production champion.
10. **Approve**: Require a human reviewer through GitHub's protected production environment.
11. **Deploy**: Promote the model to Render and verify loaded version/readiness.
12. **Audit**: Persist deployment evidence in Neon, distinguishing historical backfills from live lifecycle events.
13. **Monitor**: Persist inference telemetry and evaluate scheduled monitoring rules.
14. **Detect drift**: Compare training-reference and production feature histograms with PSI/JS; report insufficient data explicitly.
15. **Investigate**: Use GitHub Issues and monitoring records for incidents; drift alone is not proof of degraded accuracy.

## Future feedback loop

Drift-triggered retraining, updated labeled datasets, and automatic challenger generation are planned. Production promotion must retain manual approval even if retraining is automated.
