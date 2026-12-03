"""
Shared schemas: the single error format, the application exception, and health.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ErrorBody(BaseModel):
    code: str = Field(..., examples=["invalid_extension"])
    message: str = Field(..., examples=["Apenas arquivos .pdf são aceitos."])


class ErrorResponse(BaseModel):
    """Every error response uses this single format."""

    error: ErrorBody
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "error": {
                    "code": "invalid_extension",
                    "message": "Apenas arquivos .pdf são aceitos.",
                }
            }
        }
    )


class AppError(Exception):
    """Application error with a code, a readable message, and an HTTP status."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


# ----------------------------- /health ----------------------------- #

class ChatStatus(BaseModel):
    base_url: str
    model: str
    api_key_configured: bool
    tool_calling: str = Field(
        ..., examples=["desconhecido"],
        description="desconhecido | tools | fallback (detectado em runtime)",
    )


class EmbeddingStatus(BaseModel):
    base_url: str
    model: str
    api_key_configured: bool
    profile: str = Field(..., examples=["qwen3"], description="qwen3 | e5 | none")
    dimensions: Optional[int] = Field(
        None, description="EMBEDDING_DIMENSIONS configurada (None = padrão do modelo)"
    )


class DocumentCounts(BaseModel):
    total: int = 0
    processando: int = 0
    pronto: int = 0
    erro: int = 0
    desatualizado: int = 0


class HealthResponse(BaseModel):
    status: str = Field("ok", examples=["ok"])
    app: str = Field("Scholia", examples=["Scholia"])
    chat: ChatStatus
    embeddings: EmbeddingStatus
    documents: DocumentCounts
    database_path: str = Field(..., examples=["./data/app.db"])
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "ok",
                "app": "Scholia",
                "chat": {
                    "base_url": "https://openrouter.ai/api/v1",
                    "model": "google/gemma-4-31b-it:free",
                    "api_key_configured": True,
                    "tool_calling": "desconhecido",
                },
                "embeddings": {
                    "base_url": "http://localhost:11434/v1",
                    "model": "qwen3-embedding:8b",
                    "api_key_configured": True,
                    "profile": "qwen3",
                    "dimensions": None,
                },
                "documents": {
                    "total": 2, "processando": 0, "pronto": 2, "erro": 0,
                    "desatualizado": 0,
                },
                "database_path": "./data/app.db",
            }
        }
    )
