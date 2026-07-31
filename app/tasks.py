"""Celery tasks: the background image-processing pipeline.

This module contains the only CPU-bound work in the system (image
decoding/filtering/encoding); it is deliberately kept off the FastAPI
request path so a single slow job cannot block the event loop or exhaust
an HTTP client's timeout.
"""

from __future__ import annotations

import logging

from app.celery_app import celery_app
from app.image_ops import ImageProcessingError, process_image
from app.schemas import ProcessImageParams
from app.storage import StorageError, get_storage_backend

logger = logging.getLogger(__name__)

_CONTENT_TYPE_BY_FORMAT = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}
_EXTENSION_BY_FORMAT = {
    "JPEG": "jpg",
    "PNG": "png",
    "WEBP": "webp",
}


@celery_app.task(
    bind=True,
    name="app.tasks.process_image_task",
    autoretry_for=(StorageError,),
    retry_backoff=True,
    retry_kwargs={"max_retries": 3},
)
def process_image_task(
    self,  # noqa: ANN001 - bound Celery task instance
    job_id: str,
    original_key: str,
    original_url: str,
    params_dict: dict,
) -> dict:
    """Download the original image, apply the requested filter, store the result.

    Args:
        job_id: Client-visible job identifier; also used as the storage
            key prefix so a job's objects are grouped together.
        original_key: Storage key of the already-uploaded original image.
        original_url: Retrievable URL/URI of the original, forwarded
            through so the final result carries both URLs without a
            redundant storage round-trip.
        params_dict: JSON-serializable form of `ProcessImageParams`
            (Celery payloads must be JSON, not arbitrary Python objects).

    Returns:
        A dict with ``job_id``, ``filter``, ``original_url``, and
        ``processed_url`` — stored verbatim as the Celery result and
        surfaced by the job-status endpoint on success.

    Raises:
        ImageProcessingError: Propagated on decode/transform/encode
            failure; Celery records this as task state ``FAILURE`` and it
            is not retried (the input is permanently invalid, not
            transiently unavailable).
        StorageError: Propagated (after Celery's built-in retry/backoff is
            exhausted) on persistent storage I/O failure.
    """
    storage = get_storage_backend()

    logger.info("task.start job_id=%s filter=%s", job_id, params_dict.get("filter"))

    original_bytes = storage.download(original_key)
    params = ProcessImageParams.model_validate(params_dict)

    try:
        processed_bytes, output_format = process_image(original_bytes, params)
    except ImageProcessingError:
        logger.exception("task.failed job_id=%s stage=process", job_id)
        raise

    content_type = _CONTENT_TYPE_BY_FORMAT.get(output_format, "application/octet-stream")
    extension = _EXTENSION_BY_FORMAT.get(output_format, "bin")
    processed_key = f"{job_id}/processed.{extension}"
    processed_url = storage.upload(processed_key, processed_bytes, content_type)

    logger.info("task.success job_id=%s processed_key=%s", job_id, processed_key)

    return {
        "job_id": job_id,
        "filter": params.filter.value,
        "original_url": original_url,
        "processed_url": processed_url,
    }
