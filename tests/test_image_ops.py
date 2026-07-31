"""Unit tests for `app.image_ops`.

These exercise pure transform logic in-process (no Celery, no storage, no
network), so they are fast and fully deterministic.
"""

from __future__ import annotations

import io

import pytest
from PIL import Image
from pydantic import ValidationError

from app.image_ops import ImageProcessingError, process_image
from app.schemas import FilterType, ProcessImageParams


def _make_png_bytes(size: tuple[int, int] = (20, 20), color: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    image = Image.new("RGB", size, color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_grayscale_produces_single_channel_image() -> None:
    data = _make_png_bytes()
    params = ProcessImageParams(filter=FilterType.GRAYSCALE)

    output_bytes, output_format = process_image(data, params)

    result = Image.open(io.BytesIO(output_bytes))
    assert result.mode == "L"
    assert output_format == "PNG"


def test_resize_produces_target_dimensions() -> None:
    data = _make_png_bytes(size=(50, 50))
    params = ProcessImageParams(filter=FilterType.RESIZE, width=10, height=15)

    output_bytes, _ = process_image(data, params)

    result = Image.open(io.BytesIO(output_bytes))
    assert result.size == (10, 15)


def test_blur_preserves_dimensions_and_mode() -> None:
    data = _make_png_bytes(size=(30, 30))
    params = ProcessImageParams(filter=FilterType.BLUR, blur_radius=4.0)

    output_bytes, _ = process_image(data, params)

    result = Image.open(io.BytesIO(output_bytes))
    assert result.size == (30, 30)
    assert result.mode == "RGB"


def test_invalid_image_bytes_raise_processing_error() -> None:
    params = ProcessImageParams(filter=FilterType.GRAYSCALE)

    with pytest.raises(ImageProcessingError):
        process_image(b"not-an-image", params)


def test_resize_requires_both_dimensions() -> None:
    with pytest.raises(ValidationError):
        ProcessImageParams(filter=FilterType.RESIZE, width=10)


def test_blur_radius_out_of_range_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ProcessImageParams(filter=FilterType.BLUR, blur_radius=100)
