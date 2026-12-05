"""
Ingestion and document management.

Pipeline: save the upload, extract the text of each page (pypdf, in a thread),
add OCR and vision text where needed, chunk each page, embed the chunks in
batches (with format_document), then write the chunks and the ready status
('pronto') in one transaction.

Key rules:
- pypdf and database writes run in a thread (asyncio.to_thread), never on the event loop;
- vectors are normalized and stored as float32;
- the final write is a single transaction: a failure midway leaves the document
  in the error state ('erro') with no partial chunks;
- deleting removes the file, the chunks, and the record.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.db import repositories as repo
from app.db.connection import Database
from app.services import pdf_loader
from app.services.chunker import Chunk, chunk_pages
from app.services.page_extraction import PageExtractor
from app.services.embedding_client import (
    EmbeddingClient,
    EmbeddingProviderError,
    normalize_vector,
)

log = logging.getLogger("scholia.ingestion")

SCANNED_PDF_MESSAGE = (
    "This PDF has no extractable text, even with OCR. Use a PDF with selectable "
    "text or check that OCR is enabled (OCR_ENABLED=true)."
)

DOCUMENT_STATUSES = ("processando", "pronto", "erro", "desatualizado")


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class StoredChunk:
    page: int
    position: int
    text: str
    embedding: bytes
    embedding_model: str
    embedding_dimensions: int
    embedding_profile: str


class IngestionService:
    """Upload, ingestion, listing, deletion, and reindexing of documents."""

    def __init__(
        self,
        database: Database,
        embedding_client: EmbeddingClient,
        *,
        chunk_size: int,
        chunk_overlap: int,
        upload_dir: str | Path,
        settings: Any = None,
        page_extractor: Optional[PageExtractor] = None,
    ) -> None:
        self.database = database
        self.embedding_client = embedding_client
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.upload_dir = Path(upload_dir)
        self.settings = settings
        self.page_extractor = page_extractor or PageExtractor()
        self._write_lock = asyncio.Lock()

    # ---------------------------- upload ----------------------------- #

    async def save_upload(self, content: bytes, original_filename: str) -> dict:
        """Store the file under a unique UUID name and create a processing record."""
        document_id = str(uuid.uuid4())
        stored_path = self.upload_dir / f"{document_id}.pdf"
        record = {
            "id": document_id,
            "original_filename": original_filename,
            "stored_path": str(stored_path),
            "size_bytes": len(content),
            "pages": 0,
            "status": "processando",
            "error_message": None,
            "uploaded_at": _utcnow_iso(),
        }

        def _write_file() -> None:
            self.upload_dir.mkdir(parents=True, exist_ok=True)
            stored_path.write_bytes(content)

        await asyncio.to_thread(_write_file)
        await self.database.run(repo.insert_document, record)
        log.info("Upload accepted: %s (%d bytes) -> %s", original_filename, len(content), document_id)
        return record

    # ---------------------------- ingestion ---------------------------- #

    async def process_document(self, document_id: str) -> None:
        """Full pipeline, run as a background task.

        Every stage is written to the database as it starts, so the interface
        can show what is happening and how far it has got:
        iniciando -> extraindo (page n of N) -> gerando_embeddings (chunk n of N)
        -> gravando -> pronto (with indexed_at set).
        """
        try:
            await self._set_status(document_id, "processando")
            row = await self.database.run(repo.get_document, document_id)
            if row is None:
                log.error("Document %s no longer exists; ingestion cancelled.", document_id)
                return
            stored_path = row["stored_path"]

            pages = await asyncio.to_thread(pdf_loader.extract_pages, stored_path)
            if not pages:
                await self._fail(document_id, "The PDF is empty or has no pages.")
                return

            await self._progress(document_id, "extraindo", 0, len(pages))

            async def on_page(done: int, total: int) -> None:
                await self._progress(document_id, "extraindo", done, total)

            extraction = await self.page_extractor.extract(
                stored_path, pages, on_page=on_page
            )
            if not extraction.texts:
                await self._fail(document_id, SCANNED_PDF_MESSAGE)
                return

            chunks = await asyncio.to_thread(
                chunk_pages,
                extraction.texts,
                self.chunk_size,
                self.chunk_overlap,
            )
            if not chunks:
                await self._fail(document_id, SCANNED_PDF_MESSAGE)
                return

            stored = await self._embed_chunks(document_id, chunks)

            await self._progress(document_id, "gravando", None, None)
            async with self._write_lock:
                await self.database.run(
                    repo.replace_chunks_and_set_ready,
                    document_id,
                    len(pages),
                    stored,
                    extraction.report,
                )
            log.info(
                "Document ready: %s (%d page(s), %d chunk(s), %d without text).",
                document_id,
                len(pages),
                len(stored),
                len(extraction.report["without_text"]),
            )
        except EmbeddingProviderError as exc:
            await self._fail(document_id, str(exc))
        except Exception as exc:  # never leak a traceback to the client
            log.exception("Unexpected failure while processing document %s", document_id)
            await self._fail(document_id, f"Processing failed: {exc}")

    async def _progress(
        self, document_id: str, stage: str, current: Optional[int], total: Optional[int]
    ) -> None:
        await self.database.run(repo.update_progress, document_id, stage, current, total)

    async def _embed_chunks(
        self, document_id: str, chunks: list[Chunk]
    ) -> list[StoredChunk]:
        """Generate embeddings in batches (format_document) and normalize to float32."""
        async def on_embed(done: int, total: int) -> None:
            await self._progress(document_id, "gerando_embeddings", done, total)

        await self._progress(document_id, "gerando_embeddings", 0, len(chunks))
        vectors = await self.embedding_client.embed_documents(
            [chunk.text for chunk in chunks], on_progress=on_embed
        )
        if len(vectors) != len(chunks):
            raise EmbeddingProviderError(
                "The embedding provider returned the wrong number of vectors."
            )
        stored: list[StoredChunk] = []
        for chunk, vector in zip(chunks, vectors):
            vector = normalize_vector(np.asarray(vector, dtype=np.float32))
            stored.append(
                StoredChunk(
                    page=chunk.page,
                    position=chunk.position,
                    text=chunk.text,
                    embedding=vector.tobytes(),
                    embedding_model=self.embedding_client.model,
                    embedding_dimensions=int(vector.shape[0]),
                    embedding_profile=self.embedding_client.profile.name,
                )
            )
        return stored

    # ------------------------ management ------------------------------ #

    async def get_document(self, document_id: str) -> Optional[dict]:
        row = await self.database.run(repo.get_document, document_id)
        return dict(row) if row is not None else None

    async def list_documents(self) -> list[dict]:
        rows = await self.database.run(repo.list_documents)
        return [dict(row) for row in rows]

    async def delete_document(self, document_id: str) -> bool:
        row = await self.database.run(repo.get_document, document_id)
        if row is None:
            return False
        async with self._write_lock:
            await self.database.run(repo.delete_document, document_id)
        path = Path(row["stored_path"])

        def _remove_file() -> None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                log.warning("Could not remove file %s", path)

        await asyncio.to_thread(_remove_file)
        log.info("Document deleted: %s", document_id)
        return True

    async def reindex(self, todos: bool = False) -> list[dict]:
        """Documents to reprocess (regenerate their vectors).

        By default, only outdated documents ('desatualizado'). With todos=True, also
        include ready ('pronto') and failed ('erro') documents, which is useful for
        retrying after a temporary provider error.
        """
        documents = await self.list_documents()
        statuses = {"desatualizado"} if not todos else {"pronto", "desatualizado", "erro"}
        targets = [doc for doc in documents if doc["status"] in statuses]
        log.info("Reindexing scheduled for %d document(s).", len(targets))
        return targets

    async def chunk_signature(self, document_id: str) -> dict:
        """Return the embedding signature of the document's chunks for its details."""
        rows = await self.database.run(repo.list_chunks, document_id)
        if not rows:
            return {}
        return {
            "embedding_model": rows[0]["embedding_model"],
            "embedding_profile": rows[0]["embedding_profile"],
            "embedding_dimensions": rows[0]["embedding_dimensions"],
        }

    # --------------------------- helpers ----------------------------- #

    async def _set_status(
        self,
        document_id: str,
        status: str,
        error_message: Optional[str] = None,
        pages: Optional[int] = None,
    ) -> None:
        await self.database.run(
            repo.update_document_status, document_id, status, error_message, pages
        )

    async def _fail(self, document_id: str, message: str) -> None:
        log.error("Document %s failed: %s", document_id, message)
        await self._set_status(document_id, "erro", error_message=message)
