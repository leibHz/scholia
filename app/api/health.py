"""
Health route: application status and the configuration of the providers.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.db import repositories as repo
from app.db.connection import Database
from app.dependencies import get_agent, get_database, get_settings
from app.schemas.common import ChatStatus, DocumentCounts, EmbeddingStatus, HealthResponse
from app.services.agent import ChatAgent
from app.config import Settings

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Application and provider configuration status",
    description=(
        "Shows both profile configurations (chat and embeddings, without exposing keys), "
        "the tool-calling mode detected at runtime, and document counts by status."
    ),
)
async def health(
    request: Request,
    settings: Settings = Depends(get_settings),
    database: Database = Depends(get_database),
    agent: ChatAgent = Depends(get_agent),
) -> HealthResponse:
    counts = await database.run(repo.count_documents_by_status)
    return HealthResponse(
        status="ok",
        app="Scholia",
        chat=ChatStatus(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            api_key_configured=settings.llm_api_key is not None,
            tool_calling=agent.tool_mode,
        ),
        embeddings=EmbeddingStatus(
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
            api_key_configured=settings.embedding_api_key is not None,
            profile=settings.embedding_profile,
            dimensions=settings.embedding_dimensions,
        ),
        documents=DocumentCounts(**counts),
        database_path=str(settings.database_path),
    )
