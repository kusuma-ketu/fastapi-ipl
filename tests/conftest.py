"""Shared pytest fixtures.

Environment variables are set before any `app.*` module is imported so
that `app.config.get_settings()` (memoized) and `app.celery_app.celery_app`
(constructed at import time) both pick up test-safe defaults: a local,
throwaway storage directory instead of GCS, and a dedicated Redis DB index
so tests never share state with a locally running dev stack.
"""

from __future__ import annotations

import os
import tempfile

os.environ.setdefault("STORAGE_BACKEND", "local")
os.environ.setdefault("LOCAL_STORAGE_DIR", tempfile.mkdtemp(prefix="ipl-test-storage-"))
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/15")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture()
def client() -> TestClient:
    """A `TestClient` bound to the app, with default local storage config."""
    return TestClient(app)
