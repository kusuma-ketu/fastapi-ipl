"""FastAPI application: HTTP boundary for the async image-processing service.

Design: the request path does the minimum work needed to durably accept a
job — validate input, persist the original upload, enqueue a Celery task —
then returns immediately (HTTP 202) with a `job_id`. All CPU-bound image
transformation happens in `app.tasks.process_image_task`, off the request
path, so processing latency is fully decoupled from HTTP client timeouts.
"""

from __future__ import annotations

import logging
import uuid

from celery.result import AsyncResult
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from pydantic import ValidationError

from app.celery_app import celery_app
from app.config import Settings, get_settings
from app.schemas import (
    FilterType,
    HealthResponse,
    JobCreateResponse,
    JobStatus,
    JobStatusResponse,
    ProcessImageParams,
)
from app.storage import StorageBackend, StorageError, get_storage_backend
from app.tasks import process_image_task

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Async Image Processing API",
    description=(
        "Accepts image uploads, applies filters (grayscale, blur, resize) "
        "asynchronously via Celery/Redis, and stores originals and results "
        "in object storage."
    ),
    version="1.0.0",
)

_EXTENSION_BY_CONTENT_TYPE = {
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/webp": "webp",
}


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    """Liveness probe. O(1), no external dependencies checked."""
    return HealthResponse()


@app.post(
    "/jobs",
    response_model=JobCreateResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["jobs"],
)
async def create_job(
    file: UploadFile = File(..., description="Source image to process"),
    filter: FilterType = Form(..., description="Transformation to apply"),
    blur_radius: float = Form(2.0, gt=0, le=50, description="Used when filter=blur"),
    width: int | None = Form(None, gt=0, le=8000, description="Used when filter=resize"),
    height: int | None = Form(None, gt=0, le=8000, description="Used when filter=resize"),
    settings: Settings = Depends(get_settings),
    storage: StorageBackend = Depends(get_storage_backend),
) -> JobCreateResponse:
    """Accept an image upload, persist it, and enqueue background processing.

    Validation strategy (fail fast, in this order): content type against a
    server-side whitelist, filter-specific parameter cross-validation via
    `ProcessImageParams`, then a bounded read enforcing the configured
    upload size cap without buffering unbounded attacker-controlled data.

    Raises:
        HTTPException: 415 if the content type is not in the configured
            whitelist; 422 if filter parameters fail `ProcessImageParams`
            validation (e.g. ``resize`` without both dimensions) or the
            upload is empty; 413 if the upload exceeds
            `Settings.max_upload_size_bytes`; 502 if the storage backend
            rejects or fails the write.
    """
    if file.content_type not in settings.allowed_content_types_set:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported content type {file.content_type!r}; "
                f"allowed: {sorted(settings.allowed_content_types_set)}"
            ),
        )

    try:
        params = ProcessImageParams(
            filter=filter, blur_radius=blur_radius, width=width, height=height
        )
    except ValidationError as exc:
        # include_context=False drops pydantic's `ctx` dict, which can hold
        # the raw exception object from a model_validator and is not
        # JSON-serializable; loc/msg/type/input are sufficient for clients.
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=exc.errors(include_url=False, include_context=False),
        ) from exc

    max_bytes = settings.max_upload_size_bytes
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Upload exceeds the {max_bytes}-byte limit",
        )
    if not data:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Empty upload"
        )

    job_id = uuid.uuid4().hex
    extension = _EXTENSION_BY_CONTENT_TYPE.get(file.content_type, "bin")
    original_key = f"{job_id}/original.{extension}"

    try:
        original_url = storage.upload(original_key, data, file.content_type)
    except StorageError as exc:
        logger.exception("job.create storage_failure job_id=%s", job_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to persist upload: {exc}",
        ) from exc

    try:
        process_image_task.delay(
            job_id, original_key, original_url, params.model_dump(mode="json")
        )
    except Exception as exc:
        # Celery/Kombu/redis-py raise a variety of exception types for a
        # down or unreachable broker (kombu.exceptions.OperationalError,
        # redis.exceptions.ConnectionError, and even a bare RuntimeError
        # from the result backend's reconnect logic) — none share a common
        # narrow base. The original upload already succeeded, so this is
        # reported as a recoverable, retryable failure rather than a 500.
        logger.exception("job.create enqueue_failure job_id=%s", job_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Job queue is temporarily unavailable; please retry.",
        ) from exc

    logger.info("job.created job_id=%s filter=%s bytes=%d", job_id, filter.value, len(data))

    return JobCreateResponse(
        job_id=job_id, status=JobStatus.PENDING, status_url=f"/jobs/{job_id}"
    )


@app.get("/jobs/{job_id}", response_model=JobStatusResponse, tags=["jobs"])
def get_job_status(job_id: str) -> JobStatusResponse:
    """Poll the status/result of a previously enqueued job.

    Maps Celery task states onto the public `JobStatus` enum: ``RETRY`` is
    surfaced as ``STARTED`` (still in progress from the caller's
    perspective) and any unrecognized state degrades to ``PENDING`` rather
    than raising, since new Celery states could otherwise break polling
    clients.
    """
    result = AsyncResult(job_id, app=celery_app)
    celery_state = result.state

    if celery_state == "SUCCESS":
        payload = result.result or {}
        return JobStatusResponse(
            job_id=job_id,
            status=JobStatus.SUCCESS,
            filter=payload.get("filter"),
            original_url=payload.get("original_url"),
            processed_url=payload.get("processed_url"),
        )

    if celery_state == "FAILURE":
        return JobStatusResponse(
            job_id=job_id,
            status=JobStatus.FAILURE,
            error=str(result.result) if result.result else "Unknown error",
        )

    # Any other state (STARTED, RETRY, or an unrecognized future state)
    # reads as "in progress" to callers; PENDING is the only non-terminal
    # state distinct from that, and also Celery/Redis's default for an
    # unknown task id.
    status_value = JobStatus.PENDING if celery_state == "PENDING" else JobStatus.STARTED
    return JobStatusResponse(job_id=job_id, status=status_value)
