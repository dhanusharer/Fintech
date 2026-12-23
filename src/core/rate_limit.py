"""
src/core/rate_limit.py
Request rate-limiting setup via slowapi for compute-heavy analytical endpoints.
"""
from slowapi import Limiter
from slowapi.util import get_remote_address
from src.core.config import settings

limiter = Limiter(
    key_func=get_remote_address,
    enabled=settings.rate_limit_enabled,
    default_limits=[],
)
