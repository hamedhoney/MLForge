# MLForge Reproducibility

## Dataset identity

- Kaggle handle: `blastchar/telco-customer-churn`
- File: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- SHA-256: `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a`

Set `MLFORGE_DATASET_SHA256` to enable loader verification. The loader removes `customerID` and target `Churn`, converts `TotalCharges` to numeric, and returns `X, y`.

## Train/test split

The optimization pipeline uses:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=DEFAULT_CONFIG.test_size,
    stratify=y,
    random_state=DEFAULT_CONFIG.random_state,
)
```

Use the configuration and training commit recorded with the specific release. Rebuilding a reference from a different commit could produce a different split.

## Cloud workflow

1. Open **MLForge - Cloud Training** in GitHub Actions.
2. Run the workflow and confirm dataset integrity verification.
3. Inspect training and optimization outputs.
4. Review `metadata.json`, `metrics.json`, `confidence_intervals.json`, and `provenance.json`.
5. Verify release checksums before promotion.

## Expected optimization outputs

`best_model.joblib`, `metadata.json`, `metrics.json`, `confidence_intervals.json`, `provenance.json`, `optuna_trials.csv`, ROC and PR curves, confusion matrix, and SHAP summary.

## Drift reproduction

The feature-drift workflow downloads published release metadata, checks its integrity, reproduces the training split, builds fixed-bin reference histograms, reads completed-day production aggregates from Neon, and produces JSON evidence. It does not retrain the production model.

## Caveats

Floating-point results may vary across platforms and dependency versions. Data and model lineage verification is not the same as bit-for-bit training reproducibility. Production observations need adequate sample sizes for meaningful drift conclusions.
