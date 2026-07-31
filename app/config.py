"""Application configuration loaded from environment variables.

All runtime configuration is centralized here via ``pydantic-settings`` so
that every module reads validated, typed configuration instead of calling
``os.environ`` directly. This is the single external-input boundary for
process configuration; invalid configuration fails fast at startup rather
than surfacing as a runtime error deep in a request or task.
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class StorageBackendType(str, Enum):
    """Supported object storage backends."""

    GCS = "gcs"
    LOCAL = "local"


class Settings(BaseSettings):
    """Typed, validated application settings.

    Attributes:
        redis_url: Connection URL used as both the Celery broker and result
            backend.
        storage_backend: Which `StorageBackend` implementation to construct.
        gcs_bucket_name: Target bucket for the GCS backend. Required when
            ``storage_backend`` is ``gcs``.
        local_storage_dir: Filesystem directory used by the local backend.
        max_upload_size_bytes: Hard cap enforced on incoming multipart
            uploads before any processing is attempted.
        allowed_content_types: Whitelist of MIME types accepted at the
            upload boundary.
        log_level: Standard library logging level name.
        environment: Deployment environment label, used only for logging
            context (not for behavior branching).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    redis_url: str = Field(default="redis://localhost:6379/0")

    storage_backend: StorageBackendType = Field(default=StorageBackendType.LOCAL)
    gcs_bucket_name: str | None = Field(default=None)
    local_storage_dir: str = Field(default="./storage_data")

    max_upload_size_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    allowed_content_types: str = Field(default="image/jpeg,image/png,image/webp")

    log_level: str = Field(default="INFO")
    environment: str = Field(default="development")

    @field_validator("gcs_bucket_name")
    @classmethod
    def _validate_bucket_when_gcs(cls, value: str | None, info) -> str | None:
        """Ensure a bucket name is present whenever the GCS backend is used.

        Raises:
            ValueError: If ``storage_backend`` is ``gcs`` and no bucket name
                was supplied.
        """
        storage_backend = info.data.get("storage_backend")
        if storage_backend == StorageBackendType.GCS and not value:
            raise ValueError(
                "gcs_bucket_name is required when storage_backend='gcs'"
            )
        return value

    @property
    def allowed_content_types_set(self) -> frozenset[str]:
        """Parsed, whitespace-trimmed set of accepted upload MIME types."""
        return frozenset(
            content_type.strip()
            for content_type in self.allowed_content_types.split(",")
            if content_type.strip()
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide, memoized `Settings` instance.

    Using a cached factory (rather than a module-level singleton) keeps
    settings lazily constructed and makes it trivial to override in tests
    via ``get_settings.cache_clear()`` plus environment patching.
    """
    return Settings()
