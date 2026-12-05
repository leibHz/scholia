"""
Session routes: list, create, open, rename or change the document scope, and delete.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.dependencies import get_sessions
from app.schemas.common import AppError
from app.schemas.documents import DeleteResponse
from app.schemas.sessions import (
    MessageOut,
    SessionCreateRequest,
    SessionDetailResponse,
    SessionListResponse,
    SessionOut,
    SessionResponse,
    SessionUpdateRequest,
)
from app.services.sessions import UNSET, SessionService

router = APIRouter(prefix="/sessions", tags=["conversations"])


@router.get(
    "",
    response_model=SessionListResponse,
    summary="List saved conversations (most recent first)",
    description="Conversations without any saved messages do not appear in the list.",
)
async def list_sessions(
    limit: int = Query(100, ge=1, le=500),
    sessions: SessionService = Depends(get_sessions),
) -> SessionListResponse:
    items = await sessions.list(limit)
    return SessionListResponse(
        sessions=[SessionOut(**item) for item in items], total=len(items)
    )


@router.post(
    "",
    status_code=201,
    response_model=SessionResponse,
    summary="Create a conversation",
    description=(
        "`document_ids` defines which documents the model may search. "
        "`null` (the default) uses all documents, including those uploaded later."
    ),
)
async def create_session(
    body: SessionCreateRequest, sessions: SessionService = Depends(get_sessions)
) -> SessionResponse:
    session = await sessions.create(body.title, body.document_ids)
    return SessionResponse(session=SessionOut(**session))


@router.get(
    "/{session_id}",
    response_model=SessionDetailResponse,
    summary="Open a conversation with all messages and sources",
)
async def get_session(
    session_id: str, sessions: SessionService = Depends(get_sessions)
) -> SessionDetailResponse:
    session = await sessions.get(session_id)
    messages = await sessions.messages(session_id)
    return SessionDetailResponse(
        session=SessionOut(**session),
        messages=[MessageOut(**message) for message in messages],
    )


@router.patch(
    "/{session_id}",
    response_model=SessionResponse,
    summary="Rename the conversation or change the documents it may search",
)
async def update_session(
    session_id: str,
    body: SessionUpdateRequest,
    sessions: SessionService = Depends(get_sessions),
) -> SessionResponse:
    sent = body.model_fields_set  # tells "not sent" apart from "sent as null"
    if "title" not in sent and "document_ids" not in sent:
        raise AppError(
            "nothing_to_update", "Provide title or document_ids.", status_code=422
        )
    if "title" in sent and body.title is None:
        raise AppError("invalid_title", "The title cannot be empty.", status_code=422)
    session = await sessions.update(
        session_id,
        title=body.title if "title" in sent else UNSET,
        document_ids=body.document_ids if "document_ids" in sent else UNSET,
    )
    return SessionResponse(session=SessionOut(**session))


@router.delete(
    "/{session_id}",
    response_model=DeleteResponse,
    summary="Delete the conversation and its messages",
)
async def delete_session(
    session_id: str, sessions: SessionService = Depends(get_sessions)
) -> DeleteResponse:
    if not await sessions.delete(session_id):
        raise AppError("not_found", "Conversation not found.", status_code=404)
    return DeleteResponse(ok=True)
