"""
Document schemas: upload, listing, details, deletion, and reindexing.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ExtractionReport(BaseModel):
    """What happened to each page during extraction (text, OCR, vision)."""

    pages: int = Field(..., examples=[12])
    from_text: int = Field(..., description="Páginas com texto selecionável (pypdf)")
    from_ocr: int = Field(..., description="Páginas lidas por OCR")
    from_vision: int = Field(..., description="Páginas transcritas pelo modelo de visão")
    figures_described: int = Field(..., description="Páginas com figuras descritas pelo modelo de visão")
    vision_calls: int = Field(..., description="Chamadas ao modelo de visão (tentativas)")
    ocr_errors: int
    vision_errors: int
    without_text: list[int] = Field(..., description="Páginas que ficaram sem nenhum texto")
    warnings: list[str] = Field(default_factory=list)


class DocumentOut(BaseModel):
    id: str = Field(..., examples=["3f2a1b9c-..."])
    filename: str = Field(..., examples=["apostila_fotovoltaica.pdf"])
    size_bytes: int = Field(..., examples=[48213])
    pages: int = Field(..., examples=[12])
    status: str = Field(
        ...,
        examples=["pronto"],
        description="processando | pronto | erro | desatualizado",
    )
    error_message: Optional[str] = Field(
        None, examples=["PDF sem texto extraível. Use um PDF com texto selecionável."]
    )
    uploaded_at: str = Field(..., examples=["2026-11-29T14:03:11+00:00"])
    chunk_count: int = Field(..., examples=[27])
    extraction: Optional[ExtractionReport] = Field(
        None, description="Relatório da extração (OCR e visão por página)"
    )
    stage: Optional[str] = Field(
        None,
        examples=["gerando_embeddings"],
        description="iniciando | extraindo | gerando_embeddings | gravando | pronto",
    )
    progress_current: Optional[int] = Field(
        None, description="Quanto da etapa atual já foi feito (página ou trecho)"
    )
    progress_total: Optional[int] = Field(None, description="Total da etapa atual")
    indexed_at: Optional[str] = Field(
        None,
        examples=["2026-11-29T14:03:11+00:00"],
        description="Quando o documento ficou disponível para perguntas (ISO 8601)",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "3f2a1b9c-1111-2222-3333-444455556666",
                "filename": "apostila_fotovoltaica.pdf",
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

    filename: str = Field(..., examples=["notas.txt"])
    code: str = Field(..., examples=["invalid_extension"])
    message: str = Field(..., examples=["Apenas arquivos .pdf são aceitos."])


class UploadResponse(BaseModel):
    documents: list[DocumentOut] = Field(
        default_factory=list, description="Documentos aceitos (status inicial: processando)"
    )
    errors: list[UploadItemError] = Field(
        default_factory=list, description="Arquivos recusados e o motivo"
    )
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "documents": [
                    {
                        "id": "3f2a1b9c-1111-2222-3333-444455556666",
                        "filename": "apostila_fotovoltaica.pdf",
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
                        "message": "Apenas arquivos .pdf são aceitos.",
                    }
                ],
            }
        }
    )


class DocumentDetailResponse(BaseModel):
    """Detalhes com a assinatura de embedding usada nos vetores do documento."""

    document: DocumentOut
    embedding_model: Optional[str] = Field(None, examples=["qwen3-embedding:8b"])
    embedding_profile: Optional[str] = Field(None, examples=["qwen3"])
    embedding_dimensions: Optional[int] = Field(None, examples=[4096])
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "document": {
                    "id": "3f2a1b9c-...",
                    "filename": "apostila_fotovoltaica.pdf",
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
            "Se true, reindexa também documentos prontos e com erro "
            "(padrão: apenas os desatualizados)."
        ),
    )
    model_config = ConfigDict(json_schema_extra={"example": {"todos": False}})


class ReindexResponse(BaseModel):
    queued: list[DocumentOut] = Field(
        default_factory=list, description="Documentos na fila de reindexação"
    )
    total: int = Field(0, examples=[2])
