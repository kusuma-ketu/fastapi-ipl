"""API-level tests for the FastAPI HTTP boundary.

Celery task dispatch and `AsyncResult` lookups are monkeypatched so these
tests run without a live Redis/Celery worker; only the local filesystem
storage backend is exercised for real, since it needs no external service.
"""

from __future__ import annotations

import io
from typing import Any

from fastapi import status
from PIL import Image

from app import main as main_module


def _make_png_bytes(size: tuple[int, int] = (20, 20)) -> bytes:
    image = Image.new("RGB", size, (10, 20, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_health(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_job_rejects_unsupported_content_type(client) -> None:
    response = client.post(
        "/jobs",
        files={"file": ("test.gif", b"GIF89a", "image/gif")},
        data={"filter": "grayscale"},
    )
    assert response.status_code == status.HTTP_415_UNSUPPORTED_MEDIA_TYPE


def test_create_job_rejects_resize_without_dimensions(client) -> None:
    response = client.post(
        "/jobs",
        files={"file": ("test.png", _make_png_bytes(), "image/png")},
        data={"filter": "resize"},
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_create_job_rejects_empty_upload(client) -> None:
    response = client.post(
        "/jobs",
        files={"file": ("test.png", b"", "image/png")},
        data={"filter": "grayscale"},
    )
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_create_job_enqueues_and_returns_job_id(client, monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def fake_delay(job_id: str, original_key: str, original_url: str, params_dict: dict) -> None:
        captured["args"] = (job_id, original_key, original_url, params_dict)

    monkeypatch.setattr(main_module.process_image_task, "delay", fake_delay)

    response = client.post(
        "/jobs",
        files={"file": ("test.png", _make_png_bytes(), "image/png")},
        data={"filter": "grayscale"},
    )

    assert response.status_code == status.HTTP_202_ACCEPTED
    body = response.json()
    assert body["status"] == "PENDING"
    assert body["job_id"]
    assert captured["args"][0] == body["job_id"]
    assert captured["args"][3]["filter"] == "grayscale"


def test_get_job_status_maps_success(client, monkeypatch) -> None:
    class FakeResult:
        state = "SUCCESS"
        result = {
            "filter": "grayscale",
            "original_url": "file:///tmp/original.png",
            "processed_url": "file:///tmp/processed.png",
        }

    monkeypatch.setattr(main_module, "AsyncResult", lambda job_id, app: FakeResult())

    response = client.get("/jobs/some-id")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "SUCCESS"
    assert body["processed_url"] == "file:///tmp/processed.png"


def test_get_job_status_maps_failure(client, monkeypatch) -> None:
    class FakeResult:
        state = "FAILURE"
        result = "boom"

    monkeypatch.setattr(main_module, "AsyncResult", lambda job_id, app: FakeResult())

    response = client.get("/jobs/some-id")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "FAILURE"
    assert body["error"] == "boom"


def test_get_job_status_unknown_job_is_pending(client, monkeypatch) -> None:
    class FakeResult:
        state = "PENDING"
        result = None

    monkeypatch.setattr(main_module, "AsyncResult", lambda job_id, app: FakeResult())

    response = client.get("/jobs/unknown")

    assert response.status_code == 200
    assert response.json()["status"] == "PENDING"
