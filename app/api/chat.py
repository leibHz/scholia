"""
Chat route: a question inside a session, answered as a stream (SSE).

Events: "session" (id and title, sent first and again after saving), "token"
(a piece of text), "sources" (sources used), "error", and "done". The exchange is
saved only when the answer finished without errors. If the client disconnects,
the generator is cancelled and the model stream is closed.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.dependencies import get_agent, get_sessions
from app.schemas.chat import ChatRequest, SourceOut
from app.schemas.common import AppError
from app.services.agent import ChatAgent, SourcesEvent, TokenEvent
from app.services.embedding_client import EmbeddingProviderError
from app.services.llm_client import LLMProviderError
from app.services.sessions import SessionService

log = logging.getLogger("scholia.chat")

router = APIRouter(tags=["chat"])

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post(
    "/chat",
    response_class=StreamingResponse,
    summary="Ask a question about the documents (SSE streaming)",
    description=(
        "Send the question and the conversation's `session_id`. The server stores the "
        "history (the 10 most recent messages go to the model) and searches only the "
        "documents selected for the conversation. The answer arrives as Server-Sent Events:\n\n"
        '- `session`: `{"session_id": "...", "title": "..."}`, at the start and again after saving\n'
        '- `token`: `{"text": "..."}`, a piece of the answer text\n'
        '- `sources`: `{"sources": [{document_id, file, page, text, score}]}`\n'
        '- `error`: `{"code": "...", "message": "..."}`\n'
        "- `done`: `{}`, the end of the answer.\n\n"
        "The question and answer are saved only if the answer finishes without errors. "
        "The model searches the documents through tool calling when necessary."
    ),
)
async def chat(
    request: ChatRequest,
    agent: ChatAgent = Depends(get_agent),
    sessions: SessionService = Depends(get_sessions),
) -> StreamingResponse:
    # Everything that can fail with a normal HTTP error happens before the stream starts.
    created_here = request.session_id is None
    session = await (sessions.create() if created_here else sessions.get(request.session_id))
    session_id = session["id"]
    document_ids = session["document_ids"]
    if document_ids is not None and not document_ids:
        raise AppError(
            "empty_scope",
            "No documents are selected in this conversation. Select at least one document.",
            status_code=409,
        )
    history = await sessions.history(session_id)

    async def event_stream() -> AsyncIterator[str]:
        answer_parts: list[str] = []
        used_sources: list[dict] = []
        failed = False
        yield _sse("session", {"session_id": session_id, "title": session["title"]})
        try:
            async for event in agent.stream(history, request.question, document_ids=document_ids):
                if isinstance(event, TokenEvent):
                    answer_parts.append(event.text)
                    yield _sse("token", {"text": event.text})
                elif isinstance(event, SourcesEvent):
                    used_sources = [
                        SourceOut(
                            document_id=source.document_id,
                            file=source.filename,
                            page=source.page,
                            text=source.text,
                            score=round(source.score, 4),
                        ).model_dump()
                        for source in event.sources
                    ]
                    yield _sse("sources", {"sources": used_sources})
        except (LLMProviderError, EmbeddingProviderError) as exc:
            failed = True
            log.error("Provider failed during chat: %s", exc)
            yield _sse("error", {"code": "provider_error", "message": str(exc)})
        except asyncio.CancelledError:
            # client disconnected: the agent's finally block closes the model stream.
            # Nothing is saved, and an empty session left behind is purged at startup.
            raise
        except Exception:
            failed = True
            log.exception("Unexpected chat error")
            yield _sse(
                "error",
                {"code": "internal_error", "message": "Internal error while generating the answer."},
            )

        answer = "".join(answer_parts).strip()
        if not failed and not answer:
            failed = True
            yield _sse(
                "error",
                {"code": "empty_answer", "message": "The model returned no text."},
            )

        if not failed:
            try:
                title = await sessions.save_exchange(
                    session_id, request.question, answer, used_sources
                )
                if title is not None:
                    yield _sse("session", {"session_id": session_id, "title": title})
            except Exception:
                log.exception("Failed to save conversation %s", session_id)
                yield _sse(
                    "error",
                    {
                        "code": "save_failed",
                        "message": "The answer was generated, but the conversation could not be saved.",
                    },
                )
        elif created_here:
            await sessions.delete(session_id)  # nothing worth keeping from a failed first try

        yield _sse("done", {})

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=SSE_HEADERS)
