import logging
import os
import secrets
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, Header, HTTPException, Request

from mlforge.api.schemas import (
    BatchPredictionRequest,
    CustomerFeatures,
    PredictionResponse,
)
from mlforge.api.service import ModelService
from mlforge.monitoring.comparison import router as comparison_router
from mlforge.monitoring.drift_history_api import router as drift_history_router
from mlforge.monitoring.feature_collection import record_feature_distribution
from mlforge.monitoring.feature_storage import FeatureHistogramStore
from mlforge.monitoring.storage import TelemetryStore
from mlforge.monitoring.telemetry import InferenceTelemetry
from mlforge.registry.deployment_history import DeploymentHistoryReader

logger = logging.getLogger(__name__)


def get_database_url() -> str | None:
    """Return the configured SQLAlchemy database URL."""
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        return None

    if database_url.startswith("postgresql://"):
        return database_url.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1,
        )

    return database_url


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize model and persistent monitoring stores."""
    app.state.model_service = None
    app.state.model_error = None
    app.state.telemetry = InferenceTelemetry()
    app.state.telemetry_store = None
    app.state.deployment_audit_store = None
    app.state.feature_histogram_store = None

    try:
        app.state.model_service = ModelService()
        logger.info("MLForge model initialized successfully")
    except Exception:
        logger.exception("MLForge model initialization failed")
        app.state.model_error = "Model initialization failed"

    database_url = get_database_url()

    if database_url:
        try:
            app.state.telemetry_store = TelemetryStore(database_url)
            logger.info("Persistent telemetry storage configured")
        except Exception:
            logger.exception("Failed to configure telemetry storage")

        try:
            app.state.deployment_audit_store = DeploymentHistoryReader(database_url)
            logger.info("Deployment history reader configured")
        except Exception:
            logger.exception("Failed to configure deployment history")

        try:
            app.state.feature_histogram_store = FeatureHistogramStore(database_url)
            logger.info("Feature histogram storage configured")
        except Exception:
            logger.exception("Failed to configure feature histogram storage")
    else:
        logger.warning("DATABASE_URL not configured; persistent storage unavailable")

    try:
        yield
    finally:
        for name in (
            "telemetry_store",
            "deployment_audit_store",
            "feature_histogram_store",
        ):
            store = getattr(app.state, name, None)

            if store is not None:
                try:
                    store.close()
                except Exception:
                    logger.exception("Failed to close %s", name)


app = FastAPI(
    title="MLForge API",
    description=(
        "Customer churn prediction with persistent monitoring, "
        "model comparison, deployment auditing, and feature drift collection"
    ),
    version="0.4.0",
    lifespan=lifespan,
)

app.include_router(comparison_router)
app.include_router(drift_history_router)


def get_service(request: Request) -> ModelService:
    """Return the loaded model or raise a service error."""
    service = request.app.state.model_service

    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available",
        )

    return service


def get_model_version(service: ModelService) -> str:
    """Resolve the model version from service or metadata."""
    version = getattr(service, "model_version", None)

    if not version:
        metadata = getattr(service, "metadata", {})
        version = metadata.get("version", "unknown")

    return str(version)


def require_monitoring_token(token: str | None) -> None:
    """Authenticate monitoring requests."""
    expected = os.getenv("MLFORGE_MONITORING_TOKEN")

    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Monitoring access not configured",
        )

    if not token or not secrets.compare_digest(token, expected):
        raise HTTPException(
            status_code=403,
            detail="Forbidden",
        )


def record_persistent_prediction(
    request: Request,
    *,
    model_version: str,
    latency_ms: float,
    probability: float,
    prediction: int,
) -> None:
    """Persist telemetry without interrupting inference."""
    store = getattr(request.app.state, "telemetry_store", None)

    if store is None:
        return

    try:
        store.record(
            model_version=model_version,
            latency_ms=latency_ms,
            probability=probability,
            prediction=prediction,
        )
    except Exception:
        logger.exception("Failed to persist inference telemetry")


def record_prediction_features(
    request: Request,
    *,
    model_version: str,
    customer: CustomerFeatures,
) -> None:
    """Record only fixed feature-bin counts, never raw feature values."""
    store = getattr(
        request.app.state,
        "feature_histogram_store",
        None,
    )

    if store is None:
        return

    record_feature_distribution(
        store,
        model_version=model_version,
        features=customer.model_dump(),
    )


def _predict_and_record(
    customers: list[CustomerFeatures],
    request: Request,
) -> list[PredictionResponse]:
    """Execute inference and record telemetry and feature histograms."""
    collector: InferenceTelemetry = request.app.state.telemetry

    try:
        service = get_service(request)

        start = perf_counter()
        results = service.predict(customers)
        latency_ms = (perf_counter() - start) * 1000

        if len(results) != len(customers):
            raise ValueError("Prediction count does not match request size")

    except Exception:
        collector.record_error()
        raise

    model_version = get_model_version(service)

    if not results:
        return results

    per_prediction_latency = latency_ms / len(results)

    for customer, result in zip(
        customers,
        results,
        strict=True,
    ):
        collector.record(
            model_version=model_version,
            latency_ms=per_prediction_latency,
            probability=result.churn_probability,
            prediction=result.prediction,
        )

        record_persistent_prediction(
            request,
            model_version=model_version,
            latency_ms=per_prediction_latency,
            probability=result.churn_probability,
            prediction=result.prediction,
        )

        record_prediction_features(
            request,
            model_version=model_version,
            customer=customer,
        )

    return results


@app.get("/health")
def health(request: Request):
    """Return model readiness."""
    ready = request.app.state.model_service is not None

    return {
        "status": "ready" if ready else "unavailable",
        "model_loaded": ready,
    }


@app.get("/model/info")
def model_info(request: Request):
    """Return loaded model information."""
    service = get_service(request)

    return {
        "model_name": service.model_name,
        "model_version": get_model_version(service),
        "threshold": service.threshold,
        "features": service.features,
        "feature_count": len(service.features),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(
    customer: CustomerFeatures,
    request: Request,
):
    """Predict churn for one customer."""
    return _predict_and_record([customer], request)[0]


@app.post(
    "/predict/batch",
    response_model=list[PredictionResponse],
)
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request,
):
    """Predict churn for multiple customers."""
    return _predict_and_record(payload.customers, request)


@app.get("/monitoring/summary")
def monitoring_summary(
    request: Request,
    x_monitoring_token: str | None = Header(default=None),
    days: int = 30,
):
    """Return authenticated inference statistics."""
    require_monitoring_token(x_monitoring_token)

    if not 1 <= days <= 365:
        raise HTTPException(
            status_code=422,
            detail="days must be between 1 and 365",
        )

    collector: InferenceTelemetry = request.app.state.telemetry
    store = getattr(request.app.state, "telemetry_store", None)

    if store is not None:
        try:
            summary = store.summary(days=days)

            return {
                "source": "persistent_database",
                **summary,
                "process_error_count": collector.summary()["error_count"],
            }
        except Exception:
            logger.exception("Failed to retrieve persistent telemetry summary")

    return {
        "source": "process_memory",
        **collector.summary(),
    }


@app.get("/monitoring/history")
def monitoring_history(
    request: Request,
    x_monitoring_token: str | None = Header(default=None),
    days: int = 30,
    model_version: str | None = None,
):
    """Return authenticated daily inference aggregates."""
    require_monitoring_token(x_monitoring_token)

    if not 1 <= days <= 365:
        raise HTTPException(
            status_code=422,
            detail="days must be between 1 and 365",
        )

    if model_version is not None and (not model_version or len(model_version) > 64):
        raise HTTPException(
            status_code=422,
            detail="Invalid model version",
        )

    store = getattr(request.app.state, "telemetry_store", None)

    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Persistent telemetry unavailable",
        )

    try:
        result = store.history(
            days=days,
            model_version=model_version,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Failed to retrieve inference history")
        raise HTTPException(
            status_code=503,
            detail="Inference history unavailable",
        ) from exc

    return {
        "source": "persistent_database",
        **result,
    }


@app.get("/monitoring/deployments")
def deployment_history(
    request: Request,
    x_monitoring_token: str | None = Header(default=None),
    limit: int = 50,
):
    """Return authenticated deployment history."""
    require_monitoring_token(x_monitoring_token)

    if not 1 <= limit <= 100:
        raise HTTPException(
            status_code=422,
            detail="limit must be between 1 and 100",
        )

    store = getattr(
        request.app.state,
        "deployment_audit_store",
        None,
    )

    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Deployment audit storage unavailable",
        )

    try:
        deployments = store.history(limit=limit)
    except Exception as exc:
        logger.exception("Failed to retrieve deployment history")
        raise HTTPException(
            status_code=503,
            detail="Deployment history unavailable",
        ) from exc

    return {
        "source": "persistent_database",
        "deployments": deployments,
    }


@app.get("/monitoring/deployments/{run_id}/events")
def deployment_events(
    run_id: int,
    request: Request,
    x_monitoring_token: str | None = Header(default=None),
):
    """Return lifecycle events, including empty historical histories."""
    require_monitoring_token(x_monitoring_token)

    if run_id <= 0:
        raise HTTPException(
            status_code=422,
            detail="Invalid run ID",
        )

    store = getattr(
        request.app.state,
        "deployment_audit_store",
        None,
    )

    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Deployment audit storage unavailable",
        )

    try:
        if not store.exists(run_id):
            raise HTTPException(
                status_code=404,
                detail="Deployment not found",
            )

        events = store.events(run_id)

    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Failed to retrieve deployment events")
        raise HTTPException(
            status_code=503,
            detail="Deployment events unavailable",
        ) from exc

    return {
        "github_run_id": run_id,
        "events": events,
    }
