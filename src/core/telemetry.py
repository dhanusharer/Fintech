"""
src/core/telemetry.py
Stage 3J — Prometheus telemetry instrumentation (/metrics) for API latency & status monitoring.
"""
from __future__ import annotations

from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

HTTP_REQUESTS_TOTAL = Counter(
    "mulex_http_requests_total",
    "Total HTTP requests processed by MULE-X",
    ["method", "path_prefix", "status_code"],
)

HTTP_REQUEST_LATENCY_MS = Histogram(
    "mulex_http_request_duration_ms",
    "HTTP request duration in milliseconds",
    ["method", "path_prefix"],
    buckets=(5.0, 15.0, 50.0, 150.0, 500.0, 1500.0, 5000.0),
)

telemetry_router = APIRouter(tags=["Telemetry"])


def normalize_path_prefix(path: str) -> str:
    parts = [p for p in path.split("/") if p]
    if len(parts) >= 3 and parts[0] == "api" and parts[1] == "v1":
        if len(parts) >= 4 and parts[2] in {"accounts", "cases", "entities"}:
            return f"/api/v1/{parts[2]}/{{id}}" + (f"/{parts[4]}" if len(parts) >= 5 else "")
        return f"/api/v1/{parts[2]}"
    return path or "/"


@telemetry_router.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
