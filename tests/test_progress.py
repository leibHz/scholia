"""Progress reporting: stages, per-page and per-batch callbacks, and the final state."""

from __future__ import annotations

import asyncio

import numpy as np
from fastapi.testclient import TestClient

from app import create_app
from app.services import pdf_loader
from app.services.embedding_client import EmbeddingClient
from app.services.embedding_profiles import get_profile
from app.services.page_extraction import PageExtractor
from tests.conftest import make_settings
from tests.helpers import FakeEmbeddingClient, make_pdf


class TestCallbacks:
    def test_extraction_reports_each_page(self, tmp_path):
        pdf = tmp_path / "tres.pdf"
        pdf.write_bytes(make_pdf([["pagina um"], ["pagina dois"], ["pagina tres"]]))
        pages = pdf_loader.extract_pages(pdf)
        calls: list[tuple[int, int]] = []

        async def on_page(done, total):
            calls.append((done, total))

        asyncio.run(PageExtractor().extract(pdf, pages, on_page=on_page))
        assert calls == [(1, 3), (2, 3), (3, 3)]

    def test_embedding_reports_each_batch(self):
        class Recording(EmbeddingClient):
            async def _embed_batch(self, batch):
                return [np.zeros(4, dtype=np.float32) for _ in batch]

        client = Recording(
            base_url="http://127.0.0.1:9/v1",
            api_key="x",
            model="m",
            profile=get_profile("none"),
            batch_size=32,
        )
        calls: list[tuple[int, int]] = []

        async def on_progress(done, total):
            calls.append((done, total))

        texts = [f"trecho {i}" for i in range(70)]
        asyncio.run(client.embed_documents(texts, on_progress=on_progress))
        assert calls == [(32, 70), (64, 70), (70, 70)]
        asyncio.run(client.aclose())


class TestEstadoDoDocumento:
    def _upload(self, client, content: bytes):
        return client.post(
            "/documents",
            files={"files": ("apostila.pdf", content, "application/pdf")},
        )

    def test_documento_pronto_tem_etapa_e_horario_de_disponibilidade(self, tmp_path):
        settings = make_settings(tmp_path)
        app = create_app(settings, embedding_client=FakeEmbeddingClient(dims=8, profile_name="none"))
        content = make_pdf([["Conteudo da apostila sobre energia solar."]])

        with TestClient(app) as client:
            upload = self._upload(client, content)
            assert upload.status_code == 201
            doc_id = upload.json()["documents"][0]["id"]

            detail = client.get(f"/documents/{doc_id}").json()["document"]
            assert detail["status"] == "pronto"
            assert detail["stage"] == "pronto"
            assert detail["indexed_at"]  # ISO 8601, preenchido ao terminar
            assert detail["progress_current"] is None

    def test_documento_com_erro_nao_fica_com_etapa(self, tmp_path):
        settings = make_settings(tmp_path)
        app = create_app(settings, embedding_client=FakeEmbeddingClient(dims=8, profile_name="none"))
        content = make_pdf([[]])  # página sem texto: falha por design

        with TestClient(app) as client:
            upload = self._upload(client, content)
            doc_id = upload.json()["documents"][0]["id"]

            detail = client.get(f"/documents/{doc_id}").json()["document"]
            assert detail["status"] == "erro"
            assert detail["stage"] is None
            assert detail["indexed_at"] is None
