"""
Document routes: upload, listing, details, deletion, and reindexing.

The routes only receive the request, validate it with the schemas, and call the services.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path, PurePosixPath

from fastapi import APIRouter, BackgroundTasks, Depends, File, UploadFile

from app.dependencies import get_ingestion
from app.schemas.common import AppError
from app.schemas.documents import (
    DeleteResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentOut,
    ReindexRequest,
    ReindexResponse,
    UploadItemError,
    UploadResponse,
)
from app.services.ingestion import IngestionService

router = APIRouter(prefix="/documents", tags=["documents"])

ACCEPTED_MIME_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream"}


def _to_out(document: dict, chunk_count: int | None = None) -> DocumentOut:
    raw_report = document.get("extraction_report")
    extraction = json.loads(raw_report) if raw_report else None
    return DocumentOut(
        extraction=extraction,
        stage=document.get("stage"),
        progress_current=document.get("progress_current"),
        progress_total=document.get("progress_total"),
        indexed_at=document.get("indexed_at"),
        id=document["id"],
        filename=document["original_filename"],
        size_bytes=document["size_bytes"],
        pages=document["pages"],
        status=document["status"],
        error_message=document.get("error_message"),
        uploaded_at=document["uploaded_at"],
        chunk_count=(
            document["chunk_count"] if chunk_count is None else chunk_count
        ),
    )


def _validate_file(filename: str, content_type: str | None, content: bytes, limit: int) -> None:
    """Checks the .pdf extension, the MIME type, and the maximum size; rejects with a clear AppError."""
    clean_name = PurePosixPath(filename.replace("\\", "/")).name or "file.pdf"
    if Path(clean_name).suffix.lower() != ".pdf":
        raise AppError("invalid_extension", "Only .pdf files are accepted.")
    if content_type and content_type.split(";")[0].strip().lower() not in ACCEPTED_MIME_TYPES:
        raise AppError(
            "invalid_mime",
            f"File type not accepted ({content_type}). Upload a PDF.",
        )
    if len(content) == 0:
        raise AppError("invalid_file", "Empty file.")
    if len(content) > limit:
        raise AppError(
            "file_too_large",
            f"File exceeds the {limit // (1024 * 1024)} MB limit.",
        )
    if not content.startswith(b"%PDF"):
        raise AppError("invalid_file", "The file does not appear to be a valid PDF.")


@router.post(
    "",
    status_code=201,
    response_model=UploadResponse,
    summary="Upload one or more PDFs",
    description=(
        "Accepts multipart/form-data with the `files` field. Validates extension, MIME "
        "type, and size (MAX_UPLOAD_MB). Returns the created documents (initial stored "
        "status 'processando') and errors per file. Processing (extraction, chunking, "
        "embeddings) runs in the background; use GET /documents to follow it."
    ),
)
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(..., description="One or more PDF files"),
    ingestion: IngestionService = Depends(get_ingestion),
) -> UploadResponse:
    if not files:
        raise AppError("no_files", "Upload at least one PDF file.")

    limit = ingestion.settings.max_upload_mb * 1024 * 1024

    created: list[DocumentOut] = []
    errors: list[UploadItemError] = []
    for upload_file in files:
        filename = PurePosixPath(
            (upload_file.filename or "file.pdf").replace("\\", "/")
        ).name
        try:
            # reads at most limit+1 bytes, so a huge file never goes into memory whole
            content = await upload_file.read(limit + 1)
            _validate_file(filename, upload_file.content_type, content, limit)
            record = await ingestion.save_upload(content, filename)
        except AppError as exc:
            errors.append(
                UploadItemError(filename=filename, code=exc.code, message=exc.message)
            )
            continue
        background_tasks.add_task(ingestion.process_document, record["id"])
        created.append(_to_out(record, chunk_count=0))

    if not created and errors:
        first = errors[0]
        raise AppError(first.code, first.message, status_code=400)

    return UploadResponse(documents=created, errors=errors)


@router.get("", response_model=DocumentListResponse, summary="List documents")
async def list_documents(
    ingestion: IngestionService = Depends(get_ingestion),
) -> DocumentListResponse:
    documents = await ingestion.list_documents()
    return DocumentListResponse(documents=[_to_out(doc) for doc in documents])


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
    summary="Document details",
)
async def get_document(
    document_id: str,
    ingestion: IngestionService = Depends(get_ingestion),
) -> DocumentDetailResponse:
    document = await ingestion.get_document(document_id)
    if document is None:
        raise AppError("not_found", "Document not found.", status_code=404)

    signature = await ingestion.chunk_signature(document_id)
    return DocumentDetailResponse(
        document=_to_out(document),
        embedding_model=signature.get("embedding_model"),
        embedding_profile=signature.get("embedding_profile"),
        embedding_dimensions=signature.get("embedding_dimensions"),
    )


@router.delete(
    "/{document_id}",
    response_model=DeleteResponse,
    summary="Delete the document, chunks, and file",
)
async def delete_document(
    document_id: str,
    ingestion: IngestionService = Depends(get_ingestion),
) -> DeleteResponse:
    deleted = await ingestion.delete_document(document_id)
    if not deleted:
        raise AppError("not_found", "Document not found.", status_code=404)
    return DeleteResponse(ok=True)


@router.post(
    "/reindex",
    response_model=ReindexResponse,
    summary="Regenerate document vectors",
    description=(
        "By default, reprocess documents with stored status 'desatualizado' (the "
        "embedding model/profile/dimension changed). With {\"todos\": true}, also "
        "include 'pronto' and 'erro'. Reindexing runs in the background."
    ),
)
async def reindex_documents(
    request: ReindexRequest,
    background_tasks: BackgroundTasks,
    ingestion: IngestionService = Depends(get_ingestion),
) -> ReindexResponse:
    targets = await ingestion.reindex(todos=request.todos)
    for document in targets:
        background_tasks.add_task(ingestion.process_document, document["id"])
    return ReindexResponse(
        queued=[_to_out(doc) for doc in targets], total=len(targets)
    )
