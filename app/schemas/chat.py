"""
Chat schemas: a question inside a session. The answer is streamed as SSE.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=16000,
        description="Pergunta do usuário",
        examples=["Qual é a eficiência máxima citada na apostila?"],
    )
    session_id: Optional[str] = Field(
        None,
        description=(
            "Conversa em que a pergunta entra; o servidor guarda o histórico. "
            "Se omitido, uma conversa nova é criada com todos os documentos."
        ),
    )
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "Qual é a eficiência máxima citada na apostila?",
                "session_id": "8c1f6a2e-5b7d-4e0a-9f31-2d4c7b9a1e55",
            }
        }
    )


class SourceOut(BaseModel):
    """A source used in the answer: file, page, passage, and similarity score."""

    document_id: str
    file: str = Field(..., examples=["apostila_fotovoltaica.pdf"])
    page: int = Field(..., examples=[12])
    text: str = Field(..., examples=["A eficiência record em laboratório é de 47,1%..."])
    score: float = Field(..., examples=[0.5472])
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "document_id": "3f2a1b9c-...",
                "file": "apostila_fotovoltaica.pdf",
                "page": 12,
                "text": "A eficiência record em laboratório é de 47,1%, com células multi-junção.",
                "score": 0.5472,
            }
        }
    )
