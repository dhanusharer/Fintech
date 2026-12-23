"""
src/api/v1/router.py
Aggregated v1 API router for MULE-X.
"""
from fastapi import APIRouter, Depends
from src.api.v1.accounts import router as accounts_router
from src.api.v1.auth import router as auth_router
from src.api.v1.cases import router as cases_router
from src.api.v1.entities import router as entities_router
from src.api.v1.flows import router as flows_router
from src.api.v1.investigations import router as investigations_router
from src.api.v1.risk import router as risk_router
from src.api.v1.evidence import router as evidence_router
from src.api.v1.timeline import router as timeline_router
from src.api.v1.network import router as network_router
from src.api.v1.graph import router as graph_router
from src.api.v1.metrics import router as metrics_router
from src.api.v1.monitoring import router as monitoring_router
from src.api.v1.operations import router as operations_router
from src.core.auth import get_optional_read_user

v1_router = APIRouter()
v1_router.include_router(auth_router)
v1_router.include_router(cases_router)
v1_router.include_router(monitoring_router)

_read_deps = [Depends(get_optional_read_user)]
v1_router.include_router(accounts_router, dependencies=_read_deps)
v1_router.include_router(entities_router, dependencies=_read_deps)
v1_router.include_router(flows_router, dependencies=_read_deps)
v1_router.include_router(investigations_router, dependencies=_read_deps)
v1_router.include_router(risk_router, dependencies=_read_deps)
v1_router.include_router(evidence_router, dependencies=_read_deps)
v1_router.include_router(timeline_router, dependencies=_read_deps)
v1_router.include_router(network_router, dependencies=_read_deps)
v1_router.include_router(graph_router, dependencies=_read_deps)
v1_router.include_router(metrics_router, dependencies=_read_deps)
v1_router.include_router(operations_router, dependencies=_read_deps)
