"""Pydantic v2 request/response models.

These models are the single source of truth for the API's public contract;
FastAPI derives the OpenAPI schema directly from them, so field
constraints doubles as both runtime validation and documentation.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class FilterType(str, Enum):
    """Supported image transformations."""

    GRAYSCALE = "grayscale"
    BLUR = "blur"
    RESIZE = "resize"


class JobStatus(str, Enum):
    """Lifecycle states of a processing job, mirroring Celery task states."""

    PENDING = "PENDING"
    STARTED = "STARTED"
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"


class ProcessImageParams(BaseModel):
    """Validated parameters accompanying an image upload.

    Attributes:
        filter: Which transformation to apply.
        blur_radius: Gaussian blur radius in pixels. Only meaningful when
            ``filter == FilterType.BLUR``.
        width: Target width in pixels. Required when
            ``filter == FilterType.RESIZE``.
        height: Target height in pixels. Required when
            ``filter == FilterType.RESIZE``.
    """

    filter: FilterType
    blur_radius: float = Field(default=2.0, gt=0, le=50)
    width: int | None = Field(default=None, gt=0, le=8000)
    height: int | None = Field(default=None, gt=0, le=8000)

    @model_validator(mode="after")
    def _validate_filter_specific_params(self) -> "ProcessImageParams":
        """Enforce cross-field invariants the type system cannot express.

        Raises:
            ValueError: If ``filter == RESIZE`` and either dimension is
                missing.
        """
        if self.filter == FilterType.RESIZE and (self.width is None or self.height is None):
            raise ValueError(
                "'width' and 'height' are both required when filter='resize'"
            )
        return self


class JobCreateResponse(BaseModel):
    """Returned immediately after a job is enqueued (HTTP 202)."""

    job_id: str
    status: JobStatus
    status_url: str = Field(description="Poll this URL for job progress/result")


class JobStatusResponse(BaseModel):
    """Returned by the job status endpoint."""

    job_id: str
    status: JobStatus
    filter: FilterType | None = None
    original_url: str | None = None
    processed_url: str | None = None
    error: str | None = Field(
        default=None, description="Populated only when status == FAILURE"
    )


class HealthResponse(BaseModel):
    """Liveness probe payload."""

    status: str = "ok"
