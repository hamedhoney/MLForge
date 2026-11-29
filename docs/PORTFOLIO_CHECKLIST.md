# MLForge Phase 13 — Portfolio Release Checklist

- [ ] Replace the repository `README.md` with the Phase 13 version.
- [ ] Add the six `docs/` guides.
- [ ] Verify documentation against the current code and deployed workflows.
- [ ] Run Ruff and pytest in GitHub Actions.
- [ ] Check all internal and external documentation links.
- [ ] Add real dashboard screenshots (avoid exposing tokens or private data).
- [ ] Verify the live API model version and readiness.
- [ ] Set repository description and topics.
- [ ] Tag a documentation release only after validation.

Suggested description: End-to-end MLOps platform with XGBoost, Optuna, MLflow, FastAPI, Neon PostgreSQL, monitoring, drift detection, and governed CI/CD.

Suggested topics: `mlops`, `machine-learning`, `xgboost`, `fastapi`, `optuna`, `mlflow`, `model-monitoring`, `data-drift`, `github-actions`, `postgresql`.

## Install

Unzip the package at the repository root, preserving `README.md` and `docs/` paths. Review and commit:

```bash
uvx ruff check .
uvx ruff format --check .
git add README.md docs/
git commit -m "docs: complete MLForge portfolio documentation"
git push origin main
```
