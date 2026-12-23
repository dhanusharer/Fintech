"""
src/main.py
FastAPI application factory, lifecycle events, CORS, and centralized exception handling.
"""
from contextlib import asynccontextmanager
import time
import uuid
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from src.api.health import router as health_router
from src.api.v1.router import v1_router
from src.core.auth import seed_default_dev_users
from src.core.config import settings
from src.core.exceptions import AccountNotFoundError, DatasetUnavailableError, InvalidQueryError, MuleXError
from src.core.logging import logger
from src.core.rate_limit import limiter
from src.core.security import sanitize_error_message
from src.core.telemetry import (
    HTTP_REQUESTS_TOTAL,
    HTTP_REQUEST_LATENCY_MS,
    normalize_path_prefix,
    telemetry_router,
)
from src.data.store import account_store
from src.db.session import db_session_scope, init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle startup and shutdown management."""
    logger.info("Initializing MULE-X Persistent DB & Analytical Store...")
    settings.validate_production_security()
    init_db()
    with db_session_scope() as db:
        seed_default_dev_users(db)
    try:
        account_store.load()
        logger.info(f"MULE-X Backend successfully initialized with {account_store.total_accounts:,} accounts.")
    except Exception as e:
        logger.warning(f"Account store initialization warning: {e}")
    yield
    logger.info("MULE-X Backend shutting down.")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Evidence-first temporal, graph, and investigation mule-account workbench.\n\n"
            "Serves verified account profiles, risk scoring, explainable AML indicators, "
            "multi-hop graph intelligence, money flow tracing, persistent case workflows, "
            "and reproducible decision replay."
        ),
        docs_url="/docs" if settings.environment != "production" else None,
        redoc_url="/redoc" if settings.environment != "production" else None,
        openapi_url="/openapi.json" if settings.environment != "production" else None,
        lifespan=lifespan,
    )

    app.state.limiter = limiter

    @app.exception_handler(RateLimitExceeded)
    async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"error_type": "RateLimitExceeded", "message": "Request rate limit exceeded; retry shortly."},
        )

    app.add_middleware(SlowAPIMiddleware)

    # CORS Middleware (enforces browser origin policy only; JWT/RBAC enforces authentication & authorization)
    allowed_origins, allow_creds = settings.effective_cors_config()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=allow_creds,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID", "Authorization"],
    )

    # Request ID and Timing Middleware
    @app.middleware("http")
    async def request_timer_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
        start_time = time.time()
        response = await call_next(request)
        duration_ms = (time.time() - start_time) * 1000.0

        response.headers["X-Process-Time-Ms"] = f"{duration_ms:.2f}"
        response.headers["X-Request-ID"] = req_id

        norm_path = normalize_path_prefix(request.url.path)
        HTTP_REQUESTS_TOTAL.labels(method=request.method, path_prefix=norm_path, status_code=str(response.status_code)).inc()
        HTTP_REQUEST_LATENCY_MS.labels(method=request.method, path_prefix=norm_path).observe(duration_ms)

        # Log request if not health probe
        if not request.url.path.startswith("/health"):
            logger.info(
                f"{request.method} {request.url.path} -> {response.status_code} [{duration_ms:.1f}ms]",
                extra={"request_id": req_id, "duration_ms": duration_ms}
            )
        return response

    # Exception Handlers
    @app.exception_handler(AccountNotFoundError)
    async def account_not_found_handler(request: Request, exc: AccountNotFoundError):
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"error_type": "AccountNotFoundError", "message": sanitize_error_message(exc.message), "details": exc.details}
        )

    @app.exception_handler(InvalidQueryError)
    async def invalid_query_handler(request: Request, exc: InvalidQueryError):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error_type": "InvalidQueryError", "message": sanitize_error_message(exc.message), "details": exc.details}
        )

    @app.exception_handler(DatasetUnavailableError)
    async def dataset_unavailable_handler(request: Request, exc: DatasetUnavailableError):
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error_type": "DatasetUnavailableError", "message": sanitize_error_message(exc.message), "details": exc.details}
        )

    @app.exception_handler(MuleXError)
    async def general_domain_error_handler(request: Request, exc: MuleXError):
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error_type": "MuleXError", "message": sanitize_error_message(exc.message), "details": exc.details}
        )

    # Mount Routers
    app.include_router(health_router)
    app.include_router(telemetry_router)
    app.include_router(v1_router, prefix=settings.api_prefix)

    return app


app = create_app()
