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
        description="User question",
        examples=["What is the maximum efficiency stated in the textbook?"],
    )
    session_id: Optional[str] = Field(
        None,
        description=(
            "Conversation in which the question belongs; the server stores the history. "
            "If omitted, a new conversation is created with all documents."
        ),
    )
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "What is the maximum efficiency stated in the textbook?",
                "session_id": "8c1f6a2e-5b7d-4e0a-9f31-2d4c7b9a1e55",
            }
        }
    )


class SourceOut(BaseModel):
    """A source used in the answer: file, page, passage, and similarity score."""

    document_id: str
    file: str = Field(..., examples=["photovoltaics_textbook.pdf"])
    page: int = Field(..., examples=[12])
    text: str = Field(..., examples=["The record laboratory efficiency is 47.1%..."])
    score: float = Field(..., examples=[0.5472])
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "document_id": "3f2a1b9c-...",
                "file": "photovoltaics_textbook.pdf",
                "page": 12,
                "text": "The record laboratory efficiency is 47.1%, using multi-junction cells.",
                "score": 0.5472,
            }
        }
    )
