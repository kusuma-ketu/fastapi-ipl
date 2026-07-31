"""Pillow-based image transformation primitives.

Each transform is O(w·h) in time (one pass, or a small constant number of
passes, over the pixel grid) and O(w·h) in space for the output buffer;
none scale with any dimension beyond the image's own size. Gaussian blur
uses Pillow's separable-kernel implementation, which is O(w·h) rather than
the naive O(w·h·r²) of a non-separable 2D convolution.
"""

from __future__ import annotations

import io
import logging

from PIL import Image, ImageFile, UnidentifiedImageError
from PIL import ImageFilter

from app.schemas import FilterType, ProcessImageParams

logger = logging.getLogger(__name__)

# Reject truncated images instead of silently processing partial pixel data.
ImageFile.LOAD_TRUNCATED_IMAGES = False

_DEFAULT_FORMAT = "PNG"


class ImageProcessingError(Exception):
    """Raised when an image cannot be decoded or transformed."""


def load_image(data: bytes) -> Image.Image:
    """Decode raw bytes into a Pillow `Image`.

    Args:
        data: Raw image file bytes as received from the upload boundary.

    Returns:
        A decoded, loaded (not lazily-deferred) `Image.Image`.

    Raises:
        ImageProcessingError: If ``data`` is not a decodable image.
    """
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageProcessingError(f"Could not decode image: {exc}") from exc
    return image


def apply_grayscale(image: Image.Image) -> Image.Image:
    """Convert ``image`` to 8-bit grayscale ("L" mode). O(w·h)."""
    return image.convert("L")


def apply_blur(image: Image.Image, radius: float) -> Image.Image:
    """Apply a Gaussian blur of ``radius`` pixels. O(w·h).

    Args:
        radius: Standard deviation of the Gaussian kernel, in pixels.
            Must already be validated as ``> 0`` by `ProcessImageParams`.
    """
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def apply_resize(image: Image.Image, width: int, height: int) -> Image.Image:
    """Resize ``image`` to exactly ``width`` x ``height`` pixels. O(w·h).

    Uses the Lanczos resampling filter, which minimizes aliasing at the
    cost of a larger (but still constant-size, 3-lobe) kernel per output
    pixel relative to nearest-neighbor or bilinear resampling.
    """
    return image.resize((width, height), resample=Image.Resampling.LANCZOS)


_FILTER_DISPATCH = {
    FilterType.GRAYSCALE: lambda image, params: apply_grayscale(image),
    FilterType.BLUR: lambda image, params: apply_blur(image, params.blur_radius),
    FilterType.RESIZE: lambda image, params: apply_resize(
        image, params.width, params.height
    ),
}


def process_image(data: bytes, params: ProcessImageParams) -> tuple[bytes, str]:
    """Decode, transform, and re-encode an image per ``params``.

    Args:
        data: Raw source image bytes.
        params: Validated transformation parameters (see `ProcessImageParams`).

    Returns:
        A ``(encoded_bytes, output_format)`` tuple. ``output_format`` is a
        Pillow format name (e.g. ``"JPEG"``, ``"PNG"``) suitable for both
        re-encoding and constructing an HTTP ``Content-Type``.

    Raises:
        ImageProcessingError: If decoding, transforming, or encoding fails.
    """
    image = load_image(data)
    output_format = image.format or _DEFAULT_FORMAT

    try:
        transform = _FILTER_DISPATCH[params.filter]
        transformed = transform(image, params)
    except ImageProcessingError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalized to ImageProcessingError
        raise ImageProcessingError(
            f"Failed to apply filter {params.filter!r}: {exc}"
        ) from exc

    buffer = io.BytesIO()
    try:
        # JPEG cannot encode an alpha channel; flatten to RGB first.
        if output_format == "JPEG" and transformed.mode in ("RGBA", "P"):
            transformed = transformed.convert("RGB")
        transformed.save(buffer, format=output_format)
    except (OSError, KeyError) as exc:
        raise ImageProcessingError(
            f"Failed to encode result as {output_format!r}: {exc}"
        ) from exc

    logger.info(
        "image_ops.process filter=%s output_format=%s output_bytes=%d",
        params.filter.value,
        output_format,
        buffer.tell(),
    )
    return buffer.getvalue(), output_format
