"""
Central configuration for Scholia (pydantic-settings).

Everything comes from environment variables or the .env file, with no keys in
the code. The two profiles (chat and embeddings) are independent and can point
to different servers, always through an OpenAI-compatible client with a
configurable base_url (OpenRouter, Ollama, LM Studio, vLLM, Groq, OpenAI, ...).

Validation happens at creation time: an invalid URL, an empty model, or a
missing key stops the application with a clear message (ConfigError).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional
from urllib.parse import urlparse

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EMBEDDING_PROFILES: tuple[str, ...] = ("qwen3", "e5", "none")

DEFAULT_EMBEDDING_TASK = (
    "Given a question about study material, retrieve the passages that answer the question"
)


class ConfigError(Exception):
    """Invalid configuration, with a message ready to show to the user."""


def _clean(value: str) -> str:
    """Removes an inline comment (# ...) and surrounding spaces from a value read from .env."""
    return value.split("#", 1)[0].strip()


class Settings(BaseSettings):
    """All Scholia settings, read from the environment and .env."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Chat model
    # validate_default: a field missing from .env also goes through the validators below
    llm_base_url: Optional[str] = Field(default=None, validate_default=True)
    llm_api_key: Optional[SecretStr] = Field(default=None, validate_default=True)
    llm_model: Optional[str] = Field(default=None, validate_default=True)

    # Embedding model
    embedding_base_url: Optional[str] = Field(default=None, validate_default=True)
    embedding_api_key: Optional[SecretStr] = Field(default=None, validate_default=True)
    embedding_model: Optional[str] = Field(default=None, validate_default=True)
    embedding_profile: Optional[str] = "none"
    embedding_task: str = DEFAULT_EMBEDDING_TASK
    embedding_dimensions: Optional[int] = None
    embedding_batch_size: int = 32

    # Ingestion and search
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5
    max_upload_mb: int = 20

    # Database
    database_path: str = "./data/app.db"
    upload_dir: str = "./data/uploads"

    # Local OCR (RapidOCR): only runs on pages without selectable text
    ocr_enabled: bool = True
    ocr_dpi: int = 200

    # Optional vision model (multimodal): figures, charts, and pages without text.
    # Off by default, so nobody pays for figures they do not need.
    vision_enabled: bool = False
    vision_base_url: Optional[str] = None
    vision_api_key: Optional[SecretStr] = None
    vision_model: Optional[str] = None
    vision_scope: str = "figures"      # figures | all
    vision_dpi: int = 150
    vision_max_pages: int = 0          # 0 = no limit per document

    # OpenAI client (timeout and retries shared by both profiles)
    request_timeout: float = 60.0
    max_retries: int = 2

    # ------------------------------------------------------------------ #
    # Validators: messages are written for the user
    # ------------------------------------------------------------------ #

    @field_validator("llm_base_url", "embedding_base_url", mode="before")
    @classmethod
    def _url_before(cls, v: Any) -> Any:
        return _clean(v) if isinstance(v, str) else v

    @field_validator("llm_base_url", "embedding_base_url")
    @classmethod
    def _url_required(cls, v: Optional[str], info: Any) -> str:
        field = info.field_name.upper()
        if not v:
            raise ValueError(
                f"{field} is not configured. For example, use "
                "https://openrouter.ai/api/v1 or http://localhost:11434/v1 (Ollama)."
            )
        parsed = urlparse(v)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(
                f"Invalid {field}: '{v}' — it must start with http:// or https://."
            )
        return v.rstrip("/")

    @field_validator("llm_model", "embedding_model", mode="before")
    @classmethod
    def _model_before(cls, v: Any) -> Any:
        return _clean(v) if isinstance(v, str) else v

    @field_validator("llm_model", "embedding_model")
    @classmethod
    def _model_required(cls, v: Optional[str], info: Any) -> str:
        if not v or not v.strip():
            raise ValueError(
                f"{info.field_name.upper()} is not configured. Set the model in the .env file."
            )
        return v.strip()

    @field_validator("llm_api_key", "embedding_api_key")
    @classmethod
    def _key_required(cls, v: Optional[SecretStr], info: Any) -> SecretStr:
        if v is None or not v.get_secret_value().strip():
            raise ValueError(
                f"{info.field_name.upper()} is missing. For local servers (Ollama, LM Studio, "
                "vLLM), any text works, for example 'ollama'."
            )
        return v

    @field_validator("embedding_profile", mode="before")
    @classmethod
    def _profile_before(cls, v: Any) -> Any:
        if isinstance(v, str):
            cleaned = _clean(v).lower()
            return cleaned or "none"
        return v

    @field_validator("embedding_profile")
    @classmethod
    def _profile_valid(cls, v: Optional[str]) -> str:
        if v not in EMBEDDING_PROFILES:
            raise ValueError(f"Invalid EMBEDDING_PROFILE: '{v}' — use qwen3, e5, or none.")
        return str(v)

    @field_validator("embedding_dimensions", mode="before")
    @classmethod
    def _dims_empty_to_none(cls, v: Any) -> Any:
        if isinstance(v, str):
            v = _clean(v)
            if not v:
                return None
        return v

    @field_validator("embedding_dimensions")
    @classmethod
    def _dims_positive(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v <= 0:
            raise ValueError("EMBEDDING_DIMENSIONS must be a positive integer (or empty).")
        return v

    @field_validator("ocr_dpi", "vision_dpi", "vision_max_pages", mode="before")
    @classmethod
    def _int_clean(cls, v: Any) -> Any:
        return _clean(v) if isinstance(v, str) else v

    @field_validator("ocr_dpi", "vision_dpi")
    @classmethod
    def _dpi_range(cls, v: int, info: Any) -> int:
        if not 72 <= v <= 300:
            raise ValueError(f"{info.field_name.upper()} must be between 72 and 300.")
        return v

    @field_validator("vision_base_url", mode="before")
    @classmethod
    def _vision_url_before(cls, v: Any) -> Any:
        if isinstance(v, str):
            return _clean(v) or None
        return v

    @field_validator("vision_base_url")
    @classmethod
    def _vision_url_valid(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        parsed = urlparse(v)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(
                f"Invalid VISION_BASE_URL: '{v}' — it must start with http:// or https://."
            )
        return v.rstrip("/")

    @field_validator("vision_model", mode="before")
    @classmethod
    def _vision_model_before(cls, v: Any) -> Any:
        if isinstance(v, str):
            return _clean(v) or None
        return v

    @field_validator("vision_scope", mode="before")
    @classmethod
    def _vision_scope_before(cls, v: Any) -> Any:
        if isinstance(v, str):
            return _clean(v).lower() or "figures"
        return v

    @field_validator("vision_scope")
    @classmethod
    def _vision_scope_valid(cls, v: str) -> str:
        if v not in ("figures", "all"):
            raise ValueError(f"Invalid VISION_SCOPE: '{v}' — use figures or all.")
        return v

    @model_validator(mode="after")
    def _cross_fields(self) -> "Settings":
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be positive.")
        if self.chunk_overlap < 0:
            raise ValueError("CHUNK_OVERLAP cannot be negative.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if self.top_k <= 0:
            raise ValueError("TOP_K must be positive.")
        if self.max_upload_mb <= 0:
            raise ValueError("MAX_UPLOAD_MB must be positive.")
        if self.embedding_batch_size <= 0:
            raise ValueError("EMBEDDING_BATCH_SIZE must be positive.")
        if self.embedding_profile == "qwen3" and not self.embedding_task.strip():
            raise ValueError(
                "EMBEDDING_TASK is required when EMBEDDING_PROFILE=qwen3 "
                "(it is the instruction used in the Instruct/Query format)."
            )
        if self.vision_max_pages < 0:
            raise ValueError("VISION_MAX_PAGES cannot be negative (use 0 for no limit).")
        if self.vision_enabled:
            missing = []
            if not self.vision_base_url:
                missing.append("VISION_BASE_URL")
            if not self.vision_model:
                missing.append("VISION_MODEL")
            if self.vision_api_key is None or not self.vision_api_key.get_secret_value().strip():
                missing.append("VISION_API_KEY")
            if missing:
                raise ValueError(
                    "VISION_ENABLED=true requires " + ", ".join(missing)
                    + ". To disable vision, use VISION_ENABLED=false."
                )
        return self


def build_settings(**overrides: Any) -> Settings:
    """Reads the environment and .env, then validates. Errors become ConfigError with clear messages."""
    try:
        return Settings(**overrides)
    except ValidationError as exc:
        problems: list[str] = []
        for err in exc.errors():
            msg = str(err.get("msg", ""))
            msg = msg.split("Value error, ", 1)[-1]
            problems.append(f"- {msg}")
        raise ConfigError(
            "Invalid configuration. Fix the .env file:\n" + "\n".join(problems)
        ) from exc


@lru_cache
def get_settings() -> Settings:
    """Settings loaded once (production)."""
    return build_settings()
