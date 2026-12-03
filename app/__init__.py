"""
Scholia application factory: route registration, lifespan, and error handlers.

Production: `uvicorn app.main:app` (configuration read from .env).
Tests: `create_app(settings, embedding_client=...)` injects the fake embedding
client into the composition, with no global state.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api import chat, documents, health
from app.api import sessions as sessions_api
from app.config import Settings, build_settings
from app.db import repositories as repo
from app.db.connection import Database
from app.schemas.common import AppError
from app.services.agent import ChatAgent
from app.services.embedding_client import EmbeddingClient
from app.services.embedding_profiles import get_profile
from app.services.ingestion import IngestionService
from app.services.llm_client import LLMClient
from app.services.ocr import OcrEngine
from app.services.page_extraction import PageExtractor
from app.services.vision import VisionClient
from app.services.retriever import Retriever
from app.services.sessions import SessionService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)
log = logging.getLogger("scholia")

BASE_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


def create_app(
    settings: Optional[Settings] = None,
    *,
    embedding_client: Optional[EmbeddingClient] = None,
) -> FastAPI:
    """Builds the application. In production it reads .env (raises ConfigError if invalid)."""
    settings = settings if settings is not None else build_settings()
    owns_clients = embedding_client is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # --- database: schema + sync of outdated vectors --- #
        database = Database(settings.database_path)
        await asyncio.to_thread(database.init_schema)
        outdated = await database.run(
            repo.sync_stale_documents,
            settings.embedding_model,
            settings.embedding_profile,
            settings.embedding_dimensions,
        )
        if outdated:
            log.warning(
                "Documentos desatualizados (modelo/perfil/dimensão de embedding "
                "mudou desde a última indexação): %s — reindexe via POST /documents/reindex.",
                outdated,
            )

        session_service = SessionService(database)
        purged = await session_service.purge_empty()
        if purged:
            log.info("Conversas vazias removidas: %d.", purged)

        # --- services (composition, no globals) --- #
        emb = embedding_client or EmbeddingClient(
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key.get_secret_value(),
            model=settings.embedding_model,
            profile=get_profile(settings.embedding_profile, settings.embedding_task),
            dimensions=settings.embedding_dimensions,
            batch_size=settings.embedding_batch_size,
            timeout=settings.request_timeout,
            max_retries=settings.max_retries,
        )
        llm = LLMClient(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key.get_secret_value(),
            model=settings.llm_model,
            timeout=settings.request_timeout,
            max_retries=settings.max_retries,
        )
        vision = None
        if settings.vision_enabled:
            vision = VisionClient(
                base_url=settings.vision_base_url,
                api_key=settings.vision_api_key.get_secret_value(),
                model=settings.vision_model,
                timeout=settings.request_timeout,
                max_retries=settings.max_retries,
            )
        page_extractor = PageExtractor(
            ocr=OcrEngine(),
            vision=vision,
            ocr_enabled=settings.ocr_enabled,
            ocr_dpi=settings.ocr_dpi,
            vision_scope=settings.vision_scope,
            vision_dpi=settings.vision_dpi,
            vision_max_pages=settings.vision_max_pages,
        )
        retriever = Retriever(database, emb, top_k=settings.top_k)
        ingestion = IngestionService(
            database,
            emb,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            upload_dir=settings.upload_dir,
            settings=settings,
            page_extractor=page_extractor,
        )
        agent = ChatAgent(
            llm, retriever,
        )

        app.state.settings = settings
        app.state.database = database
        app.state.embedding_client = emb
        app.state.llm_client = llm
        app.state.retriever = retriever
        app.state.ingestion = ingestion
        app.state.agent = agent
        app.state.sessions = session_service

        log.info(
            "Scholia pronto. chat=%s (%s) | embeddings=%s (%s/%s)",
            settings.llm_model, settings.llm_base_url,
            settings.embedding_model, settings.embedding_base_url,
            settings.embedding_profile,
        )
        yield

        closers = ([emb.aclose] if owns_clients else []) + [llm.aclose]
        if vision is not None:
            closers.append(vision.aclose)
        for closer in closers:
            try:
                await closer()
            except Exception:
                log.debug("Falha ao fechar cliente", exc_info=True)
        log.info("Scholia encerrado.")

    app = FastAPI(
        title="Scholia",
        version="1.0.0",
        description=(
            "Assistente de estudos com RAG local: envie PDFs (apostilas, slides, "
            "anotações) e pergunte sobre o conteúdo. Respostas apenas com base nos "
            "trechos dos documentos, citando arquivo e página. Provedores de chat e "
            "embeddings são OpenAI-compatible e configuráveis por base_url."
        ),
        lifespan=lifespan,
    )

    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(sessions_api.router)
    app.include_router(chat.router)
    app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

    # ------------------------- handlers de erro ----------------------- #

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details = []
        for error in exc.errors():
            location = ".".join(
                str(part) for part in error.get("loc", ()) if part not in ("body",)
            )
            message = str(error.get("msg", "valor inválido"))
            details.append(f"{location}: {message}" if location else message)
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "; ".join(details)[:500],
                }
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": f"http_{exc.status_code}",
                    "message": str(exc.detail),
                }
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        # the traceback goes to the log, never to the client
        log.exception("Erro não tratado: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "Erro interno. Consulte o log do servidor.",
                }
            },
        )

    # ------------------------------ pages --------------------------- #

    @app.get("/", include_in_schema=False)
    async def index(request: Request):
        return templates.TemplateResponse(request, "index.html")

    return app
