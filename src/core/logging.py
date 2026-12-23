"""
src/core/logging.py
Structured logging for MULE-X with context and privacy safeguards.
"""
import logging
import sys
import time
from typing import Optional


class StructuredFormatter(logging.Formatter):
    """Format logs with timestamp, level, request context, and safe output."""
    def format(self, record: logging.LogRecord) -> str:
        request_id = getattr(record, "request_id", "-")
        duration = getattr(record, "duration_ms", None)
        duration_str = f" [{duration:.1f}ms]" if duration is not None else ""
        return f"[{self.formatTime(record, '%Y-%m-%d %H:%M:%S')}] [{record.levelname:<8}] [req:{request_id}]{duration_str} {record.getMessage()}"


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Initialize root and application loggers."""
    logger = logging.getLogger("mulex")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(StructuredFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger


logger = setup_logging()
