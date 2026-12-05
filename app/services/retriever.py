"""
Cosine similarity search over the stored vectors.

Document vectors are normalized at ingestion time, and the query is normalized
here, so cosine similarity reduces to a dot product (numpy). Documents with
stored status 'desatualizado', 'erro', or 'processando' never enter the search.
If the query dimension differs from the stored one at runtime, the mismatched
documents are marked as outdated.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from app.db import repositories as repo
from app.db.connection import Database
from app.services.embedding_client import EmbeddingClient, normalize_vector

log = logging.getLogger("scholia.retriever")


@dataclass
class Source:
    """A retrieved passage, with everything a citation needs."""

    document_id: str
    filename: str
    page: int
    text: str
    score: float


class Retriever:
    def __init__(
        self,
        database: Database,
        embedding_client: EmbeddingClient,
        top_k: int = 5,
    ) -> None:
        self.database = database
        self.embedding_client = embedding_client
        self.top_k = top_k

    async def search(
        self,
        query: str,
        document_id: Optional[str] = None,
        document_ids: Optional[Sequence[str]] = None,
    ) -> list[Source]:
        """Returns the TOP_K most relevant passages, with file and page.

        document_ids is the set of documents the search may use (None means all).
        document_id narrows it further to one document, and it can never widen it:
        a document outside document_ids is never searched, whatever the caller asks.
        """
        scope = _effective_scope(document_ids, document_id)
        if scope is not None and not scope:
            return []  # nothing selected, so no embedding call is made
        rows = await self.database.run(repo.load_active_chunks, scope)
        if not rows:
            return []  # no documents, so no embedding call is made

        query_vector = normalize_vector(
            await self.embedding_client.embed_query(query)
        )

        matching = [
            row for row in rows
            if row["embedding_dimensions"] == query_vector.shape[0]
        ]
        stale_ids = sorted(
            {
                row["document_id"]
                for row in rows
                if row["embedding_dimensions"] != query_vector.shape[0]
            }
        )
        if stale_ids:
            log.warning(
                "Documents have an embedding dimension different from the query "
                "(%s); marked as outdated and excluded from search.",
                stale_ids,
            )
            await self.database.run(repo.mark_documents_outdated, stale_ids)
        if not matching:
            return []

        matrix = np.array(
            [np.frombuffer(row["embedding"], dtype=np.float32) for row in matching],
            dtype=np.float32,
        )
        scores = matrix @ query_vector  # produto escalar = cosseno (vetores norm.)
        order = np.argsort(-scores)[: self.top_k]

        sources: list[Source] = []
        for index in order:
            row = matching[index]
            sources.append(
                Source(
                    document_id=row["document_id"],
                    filename=row["filename"],
                    page=row["page"],
                    text=row["text"],
                    score=float(scores[index]),
                )
            )
        return sources


def _effective_scope(
    allowed: Optional[Sequence[str]], requested: Optional[str]
) -> Optional[list[str]]:
    """Combines the session's document set with a single document the model asked for."""
    if requested is None:
        return None if allowed is None else list(allowed)
    if allowed is None or requested in allowed:
        return [requested]
    return []
