"""Object storage abstraction.

Two implementations exist behind a common `StorageBackend` interface:

* `GCSStorage` — production backend backed by Google Cloud Storage.
* `LocalStorage` — filesystem-backed backend used for local development
  and tests so the app runs without live GCP credentials.

Complexity: every operation is a single blob read/write, i.e. O(n) in the
size of the image payload with O(1) additional memory overhead beyond the
buffer itself; no algorithmic optimization applies at this layer.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

from app.config import Settings, StorageBackendType, get_settings

logger = logging.getLogger(__name__)

_SIGNED_URL_TTL = timedelta(hours=1)


class StorageError(Exception):
    """Raised when a storage backend fails to read or write an object.

    Wraps the underlying provider exception so callers depend on a single,
    provider-agnostic error type.
    """


class StorageBackend(ABC):
    """Interface for content-addressable object storage.

    Implementations must be safe to share across threads/greenlets within
    a single worker process; no mutable shared state is held beyond the
    underlying SDK client.
    """

    @abstractmethod
    def upload(self, key: str, data: bytes, content_type: str) -> str:
        """Persist ``data`` under ``key`` and return a retrievable URL/URI.

        Args:
            key: Object key, e.g. ``"{job_id}/original.jpg"``.
            data: Raw object bytes.
            content_type: MIME type stored as object metadata.

        Returns:
            A URL or URI that identifies the stored object.

        Raises:
            StorageError: If the write fails for any reason.
        """

    @abstractmethod
    def download(self, key: str) -> bytes:
        """Fetch the raw bytes previously stored under ``key``.

        Raises:
            StorageError: If the object does not exist or the read fails.
        """


class LocalStorage(StorageBackend):
    """Filesystem-backed storage rooted at ``base_dir``.

    Intended for local development and automated tests only; it is not a
    substitute for GCS's durability, access control, or multi-instance
    availability guarantees.
    """

    def __init__(self, base_dir: str) -> None:
        self._base_dir = Path(base_dir).resolve()
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        """Map a storage key to an on-disk path, rejecting path traversal.

        Raises:
            StorageError: If ``key`` would resolve outside ``base_dir``.
        """
        candidate = (self._base_dir / key).resolve()
        if self._base_dir not in candidate.parents and candidate != self._base_dir:
            raise StorageError(f"Rejected unsafe storage key: {key!r}")
        return candidate

    def upload(self, key: str, data: bytes, content_type: str) -> str:
        path = self._resolve(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        except OSError as exc:
            raise StorageError(f"Failed to write local object {key!r}: {exc}") from exc
        logger.info("storage.upload backend=local key=%s bytes=%d", key, len(data))
        return path.as_uri()

    def download(self, key: str) -> bytes:
        path = self._resolve(key)
        try:
            return path.read_bytes()
        except OSError as exc:
            raise StorageError(f"Failed to read local object {key!r}: {exc}") from exc


class GCSStorage(StorageBackend):
    """Google Cloud Storage-backed implementation.

    Authenticates via Application Default Credentials (typically a service
    account JSON key referenced by ``GOOGLE_APPLICATION_CREDENTIALS``); no
    credential material is handled directly by this class.
    """

    def __init__(self, bucket_name: str) -> None:
        # Imported lazily so environments using only the local backend
        # (e.g. unit tests) do not require the google-cloud-storage
        # dependency's transitive network/auth setup at import time.
        from google.cloud import storage as gcs

        self._client = gcs.Client()
        self._bucket = self._client.bucket(bucket_name)

    def upload(self, key: str, data: bytes, content_type: str) -> str:
        blob = self._bucket.blob(key)
        try:
            blob.upload_from_string(data, content_type=content_type)
        except Exception as exc:  # noqa: BLE001 - re-raised as StorageError
            raise StorageError(f"Failed to upload GCS object {key!r}: {exc}") from exc
        logger.info(
            "storage.upload backend=gcs bucket=%s key=%s bytes=%d",
            self._bucket.name,
            key,
            len(data),
        )
        return self._retrievable_url(blob)

    def download(self, key: str) -> bytes:
        blob = self._bucket.blob(key)
        try:
            return blob.download_as_bytes()
        except Exception as exc:  # noqa: BLE001 - re-raised as StorageError
            raise StorageError(f"Failed to download GCS object {key!r}: {exc}") from exc

    def _retrievable_url(self, blob) -> str:  # noqa: ANN001 - google SDK type
        """Prefer a time-limited signed URL; fall back to a gs:// URI.

        Signed URL generation requires a private key (service account JSON
        credentials); it is unavailable when running under credential types
        that cannot sign locally (e.g. some metadata-server-issued tokens).
        In that case callers still get a valid, if not directly browser-
        fetchable, object reference.
        """
        try:
            return blob.generate_signed_url(expiration=_SIGNED_URL_TTL, method="GET")
        except Exception as exc:  # noqa: BLE001 - deliberate soft fallback
            logger.warning(
                "storage.signed_url_unavailable key=%s error=%s", blob.name, exc
            )
            return f"gs://{self._bucket.name}/{blob.name}"


def build_storage_backend(settings: Settings) -> StorageBackend:
    """Construct the `StorageBackend` selected by ``settings``.

    Raises:
        StorageError: If ``settings.storage_backend`` is ``gcs`` without a
            configured bucket name (defensive check; `Settings` validation
            should already prevent this).
    """
    if settings.storage_backend is StorageBackendType.GCS:
        if not settings.gcs_bucket_name:
            raise StorageError("GCS storage backend requires gcs_bucket_name")
        return GCSStorage(settings.gcs_bucket_name)
    return LocalStorage(settings.local_storage_dir)


@lru_cache(maxsize=1)
def get_storage_backend() -> StorageBackend:
    """Return the process-wide, memoized `StorageBackend` instance."""
    return build_storage_backend(get_settings())
