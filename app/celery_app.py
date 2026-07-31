"""Celery application factory.

Redis serves as both the message broker and the result backend, so job
status can be polled via `celery.result.AsyncResult` without a separate
datastore. Task payloads are restricted to JSON (no pickle) to avoid
deserializing arbitrary objects from the broker, which is an untrusted-
input boundary once anything else can publish to the same Redis instance.
"""

from __future__ import annotations

import logging

from celery import Celery

from app.config import get_settings

settings = get_settings()

celery_app = Celery(
    "image_processing",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["app.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    result_expires=60 * 60 * 24,  # 24h; bounds unbounded Redis growth.
    worker_prefetch_multiplier=1,  # fair dispatch for variable-cost image jobs
    task_acks_late=True,  # redeliver on worker crash mid-processing
    broker_connection_retry_on_startup=True,
)

logging.basicConfig(level=settings.log_level)
