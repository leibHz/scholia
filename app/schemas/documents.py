"""
Document schemas: upload, listing, details, deletion, and reindexing.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ExtractionReport(BaseModel):
    """What happened to each page during extraction (text, OCR, vision)."""

    pages: int = Field(..., examples=[12])
    from_text: int = Field(..., description="Pages with selectable text (pypdf)")
    from_ocr: int = Field(..., description="Pages read by OCR")
    from_vision: int = Field(..., description="Pages transcribed by the vision model")
    figures_described: int = Field(..., description="Pages with figures described by the vision model")
    vision_calls: int = Field(..., description="Vision model calls (attempts)")
    ocr_errors: int
    vision_errors: int
    without_text: list[int] = Field(..., description="Pages left without any text")
    warnings: list[str] = Field(default_factory=list)


class DocumentOut(BaseModel):
    id: str = Field(..., examples=["3f2a1b9c-..."])
    filename: str = Field(..., examples=["photovoltaics_textbook.pdf"])
    size_bytes: int = Field(..., examples=[48213])
    pages: int = Field(..., examples=[12])
    status: str = Field(
        ...,
        examples=["pronto"],
        description="Stored status: processando | pronto | erro | desatualizado",
    )
    error_message: Optional[str] = Field(
        None, examples=["This PDF has no extractable text. Use a PDF with selectable text."]
    )
    uploaded_at: str = Field(..., examples=["2026-11-29T14:03:11+00:00"])
    chunk_count: int = Field(..., examples=[27])
    extraction: Optional[ExtractionReport] = Field(
        None, description="Extraction report (OCR and vision per page)"
    )
    stage: Optional[str] = Field(
        None,
        examples=["gerando_embeddings"],
        description="Stored stage: iniciando | extraindo | gerando_embeddings | gravando | pronto",
    )
    progress_current: Optional[int] = Field(
        None, description="Progress within the current stage (page or chunk)"
    )
    progress_total: Optional[int] = Field(None, description="Total for the current stage")
    indexed_at: Optional[str] = Field(
        None,
        examples=["2026-11-29T14:03:11+00:00"],
        description="When the document became available for questions (ISO 8601)",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "3f2a1b9c-1111-2222-3333-444455556666",
                "filename": "photovoltaics_textbook.pdf",
                "size_bytes": 48213,
                "pages": 12,
                "status": "pronto",
                "error_message": None,
                "uploaded_at": "2026-11-29T14:03:11+00:00",
                "chunk_count": 27,
            }
        }
    )


class DocumentListResponse(BaseModel):
    documents: list[DocumentOut] = Field(default_factory=list)


class UploadItemError(BaseModel):
    """Error for one specific file in a multi-file upload."""

    filename: str = Field(..., examples=["notes.txt"])
    code: str = Field(..., examples=["invalid_extension"])
    message: str = Field(..., examples=["Only .pdf files are accepted."])


class UploadResponse(BaseModel):
    documents: list[DocumentOut] = Field(
        default_factory=list, description="Accepted documents (initial stored status: processando)"
    )
    errors: list[UploadItemError] = Field(
        default_factory=list, description="Rejected files and the reason"
    )
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "documents": [
                    {
                        "id": "3f2a1b9c-1111-2222-3333-444455556666",
                        "filename": "photovoltaics_textbook.pdf",
                        "size_bytes": 48213,
                        "pages": 0,
                        "status": "processando",
                        "error_message": None,
                        "uploaded_at": "2026-11-29T14:03:11+00:00",
                        "chunk_count": 0,
                    }
                ],
                "errors": [
                    {
                        "filename": "notas.txt",
                        "code": "invalid_extension",
                        "message": "Only .pdf files are accepted.",
                    }
                ],
            }
        }
    )


class DocumentDetailResponse(BaseModel):
    """Details with the embedding signature used for the document's vectors."""

    document: DocumentOut
    embedding_model: Optional[str] = Field(None, examples=["qwen3-embedding:8b"])
    embedding_profile: Optional[str] = Field(None, examples=["qwen3"])
    embedding_dimensions: Optional[int] = Field(None, examples=[4096])
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "document": {
                    "id": "3f2a1b9c-...",
                    "filename": "photovoltaics_textbook.pdf",
                    "size_bytes": 48213,
                    "pages": 12,
                    "status": "pronto",
                    "error_message": None,
                    "uploaded_at": "2026-11-29T14:03:11+00:00",
                    "chunk_count": 27,
                },
                "embedding_model": "qwen3-embedding:8b",
                "embedding_profile": "qwen3",
                "embedding_dimensions": 4096,
            }
        }
    )


class DeleteResponse(BaseModel):
    ok: bool = Field(..., examples=[True])


class ReindexRequest(BaseModel):
    todos: bool = Field(
        False,
        description=(
            "If true, also reindex ready and failed documents "
            "(default: only outdated documents)."
        ),
    )
    model_config = ConfigDict(json_schema_extra={"example": {"todos": False}})


class ReindexResponse(BaseModel):
    queued: list[DocumentOut] = Field(
        default_factory=list, description="Documents queued for reindexing"
    )
    total: int = Field(0, examples=[2])
