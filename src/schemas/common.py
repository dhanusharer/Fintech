"""
src/schemas/common.py
Generic pagination and error schemas.
"""
from typing import Generic, List, Optional, TypeVar
from pydantic import BaseModel, Field

T = TypeVar("T")


class PaginatedResponse(BaseModel, Generic[T]):
    """Standardized envelope for paginated collections."""
    items: List[T] = Field(description="Page items")
    total: int = Field(description="Total count of items matching the query")
    page: int = Field(description="Current page index (1-based)")
    page_size: int = Field(description="Number of items per page")
    total_pages: int = Field(description="Total number of pages")


class OffsetPaginationMeta(BaseModel):
    """Explicit offset/limit pagination metadata preventing silent truncation."""
    offset: int = Field(ge=0, description="Zero-based starting index into sorted collection")
    limit: int = Field(ge=1, description="Applied page size limit (API endpoints enforce <= 100)")
    total: int = Field(ge=0, description="Exact total items matching the active query/filter")
    returned: int = Field(ge=0, description="Number of items returned in this slice")
    has_more: bool = Field(description="True when offset + returned < total")
    next_offset: Optional[int] = Field(
        default=None,
        description="Next zero-based offset when has_more is true; null otherwise",
    )


class APIError(BaseModel):
    """Standardized error envelope."""
    error_type: str = Field(description="Error classification name")
    message: str = Field(description="Human-readable error explanation")
    details: Optional[dict] = Field(default=None, description="Optional diagnostic details")
