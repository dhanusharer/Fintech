"""
src/core/exceptions.py
Domain-specific exceptions and HTTP error mappings for MULE-X.
"""
from typing import Any, Dict, Optional


class MuleXError(Exception):
    """Base exception for all MULE-X domain errors."""
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class AccountNotFoundError(MuleXError):
    """Raised when a requested account ID does not exist in the serving dataset."""
    pass


class InvalidQueryError(MuleXError):
    """Raised when query parameters fail domain validation."""
    pass


class DatasetUnavailableError(MuleXError):
    """Raised when required dataset tables or serving parquets are missing."""
    pass


class ModelArtifactUnavailableError(MuleXError):
    """Raised when a requested model artifact is not loaded or missing."""
    pass


class TransactionQueryError(MuleXError):
    """Raised when transaction extraction or filtering fails."""
    pass


class InvalidRiskPolicyError(MuleXError):
    """Raised when the risk policy file is corrupt or invalid."""
    pass
