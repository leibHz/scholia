"""
Session schemas: create, list, details, and update (title and document scope).
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.chat import SourceOut


class SessionOut(BaseModel):
    id: str = Field(..., examples=["8c1f6a2e-5b7d-4e0a-9f31-2d4c7b9a1e55"])
    title: Optional[str] = Field(None, examples=["What are polynomials?"])
    created_at: str = Field(..., examples=["2026-11-29T14:03:11.120000+00:00"])
    updated_at: str = Field(..., description="Time of the last saved message")
    message_count: int = Field(..., examples=[6])
    document_ids: Optional[list[str]] = Field(
        None,
        description=(
            "Documents the model may search in this session. null means all "
            "documents, including the ones uploaded later."
        ),
    )


class SessionResponse(BaseModel):
    session: SessionOut


class SessionListResponse(BaseModel):
    sessions: list[SessionOut]
    total: int


class MessageOut(BaseModel):
    id: int
    role: str = Field(..., examples=["assistant"], description="user | assistant")
    content: str
    sources: list[SourceOut] = Field(
        default_factory=list, description="Sources used in the answer (assistant only)"
    )
    created_at: str


class SessionDetailResponse(BaseModel):
    session: SessionOut
    messages: list[MessageOut]


class SessionCreateRequest(BaseModel):
    title: Optional[str] = Field(None, min_length=1, max_length=120)
    document_ids: Optional[list[str]] = Field(
        None,
        max_length=500,
        description="null selects all documents; a list selects exactly those documents",
    )
    model_config = ConfigDict(json_schema_extra={"example": {"document_ids": None}})


class SessionUpdateRequest(BaseModel):
    """Send only what changes. document_ids: null selects all documents."""

    title: Optional[str] = Field(None, min_length=1, max_length=120)
    document_ids: Optional[list[str]] = Field(None, max_length=500)
    model_config = ConfigDict(
        json_schema_extra={"example": {"document_ids": ["3f2a1b9c-0000-0000-0000-000000000000"]}}
    )
