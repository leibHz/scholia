"""
Chat sessions: persistence, document scope, and history.

A session stores its messages and the set of documents the model may search.
The server owns the history now, so the client only sends the new question and
the id of the session. An exchange (question and answer) is saved together,
and only after the answer finished without errors: a failed or cancelled
answer leaves no half-saved turn that the next request would send to the model.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional, Sequence

from app.db import repositories as repo
from app.db.connection import Database
from app.schemas.common import AppError

MAX_HISTORY_MESSAGES = 10
TITLE_MAX_LENGTH = 60
EMPTY_SESSION_MAX_AGE = timedelta(days=1)

UNSET = object()  # marks "field not sent" in updates, because None already means "all documents"


def make_title(question: str) -> str:
    """A short title from the first question: collapsed whitespace, cut at a word boundary."""
    text = re.sub(r"\s+", " ", question).strip()
    if len(text) <= TITLE_MAX_LENGTH:
        return text
    cut = text[:TITLE_MAX_LENGTH].rsplit(" ", 1)[0] or text[:TITLE_MAX_LENGTH]
    return cut + "..."


class SessionService:
    def __init__(self, database: Database) -> None:
        self.database = database

    # ------------------------------------------------------------------ #

    async def create(
        self,
        title: Optional[str] = None,
        document_ids: Optional[Sequence[str]] = None,
    ) -> dict:
        documents = await self._validate_documents(document_ids)
        session_id = str(uuid.uuid4())
        await self.database.run(repo.create_session, session_id, title, documents)
        return await self.get(session_id)

    async def get(self, session_id: str) -> dict:
        session = await self.database.run(repo.get_session, session_id)
        if session is None:
            raise AppError("not_found", "Conversa não encontrada.", status_code=404)
        return session

    async def list(self, limit: int = 100) -> list[dict]:
        return await self.database.run(repo.list_sessions, limit)

    async def update(
        self,
        session_id: str,
        *,
        title: object = UNSET,
        document_ids: object = UNSET,
    ) -> dict:
        await self.get(session_id)  # 404 before changing anything
        if document_ids is not UNSET:
            documents = await self._validate_documents(document_ids)
            await self.database.run(repo.set_session_documents, session_id, documents)
        if title is not UNSET:
            await self.database.run(repo.rename_session, session_id, title)
        return await self.get(session_id)

    async def delete(self, session_id: str) -> bool:
        return await self.database.run(repo.delete_session, session_id)

    async def messages(self, session_id: str) -> list[dict]:
        await self.get(session_id)
        return await self.database.run(repo.list_messages, session_id)

    async def history(self, session_id: str) -> list[dict]:
        return await self.database.run(
            repo.recent_messages, session_id, MAX_HISTORY_MESSAGES
        )

    async def save_exchange(
        self, session_id: str, question: str, answer: str, sources: Sequence[dict]
    ) -> Optional[str]:
        """Saves one question and its answer. Returns the session title, or None if the
        session was deleted in the meantime."""
        try:
            return await self.database.run(
                repo.append_exchange,
                session_id,
                question,
                answer,
                list(sources),
                make_title(question),
            )
        except LookupError:
            return None

    async def purge_empty(self) -> int:
        """Removes sessions that were created but never received a saved message."""
        cutoff = (datetime.now(timezone.utc) - EMPTY_SESSION_MAX_AGE).isoformat(
            timespec="microseconds"
        )
        return await self.database.run(repo.purge_empty_sessions, cutoff)

    # ------------------------------------------------------------------ #

    async def _validate_documents(self, document_ids) -> Optional[list[str]]:
        if document_ids is None:
            return None
        unique = list(dict.fromkeys(document_ids))
        found = await self.database.run(repo.existing_document_ids, unique)
        missing = [document_id for document_id in unique if document_id not in found]
        if missing:
            raise AppError(
                "unknown_document",
                "Documento não encontrado: " + ", ".join(missing[:3]) + ".",
                status_code=422,
            )
        return unique
