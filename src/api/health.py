"""
src/api/health.py
FastAPI health, readiness, and liveness probes.
"""
from fastapi import APIRouter
from src.core.config import settings
from src.data.store import account_store
from src.db.session import check_db_health
from src.schemas.metrics import HealthResponse

router = APIRouter(prefix="/health", tags=["System Health"])

_REQUIRED_MODEL_FILES = (
    "model_registry.json",
    "lgb_models.pkl",
    "xgb_models.pkl",
    "cb_models.pkl",
    "feature_cols.pkl",
)


def _check_model_artifacts_ready() -> bool:
    return all((settings.models_dir / fname).exists() for fname in _REQUIRED_MODEL_FILES)


def _build_health_payload() -> HealthResponse:
    serving_ready = account_store.is_loaded and account_store.total_accounts > 0
    models_ready = _check_model_artifacts_ready()
    db_ready = check_db_health()
    overall_ok = serving_ready and models_ready and db_ready
    return HealthResponse(
        status="ok" if overall_ok else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        serving_data_ready=serving_ready,
        model_artifacts_ready=models_ready,
        database_ready=db_ready,
        total_accounts_indexed=account_store.total_accounts,
    )


@router.get("", response_model=HealthResponse, summary="Health Check", description="Verify system and serving data health.")
@router.get("/", response_model=HealthResponse, summary="Health Check", include_in_schema=False)
def health_check():
    return _build_health_payload()


@router.get("/live", summary="Liveness Probe", description="Check if the application process is running.")
def liveness_check():
    return {"status": "alive", "timestamp": "ok"}


@router.get("/ready", response_model=HealthResponse, summary="Readiness Probe", description="Verify serving data, model artifacts, and database readiness.")
def readiness_check():
    return _build_health_payload()
