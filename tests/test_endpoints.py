"""
Endpoint tests with TestClient: upload, listing, detail, deletion, and health.
"""

from __future__ import annotations

import json
import pathlib

import pytest
from fastapi.testclient import TestClient

from app import create_app
from app.config import ConfigError
from app.db import repositories as repo
from tests.conftest import make_settings
from tests.helpers import FakeEmbeddingClient, make_pdf


@pytest.fixture
def app_and_clients(tmp_path):
    settings = make_settings(tmp_path)
    fake_embedding = FakeEmbeddingClient(dims=8, profile_name="none")
    app = create_app(settings, embedding_client=fake_embedding)
    return app, fake_embedding


@pytest.fixture
def client(app_and_clients):
    app, _ = app_and_clients
    with TestClient(app) as test_client:
        yield test_client


def _upload(client, name="apostila.pdf", content=None):
    content = content or make_pdf([["A eficiencia do painel e de 47 por cento em laboratorio."]])
    return client.post(
        "/documents", files={"files": (name, content, "application/pdf")}
    )


class TestConfigInvalida:
    def test_create_app_sem_settings_levanta_config_error(self, monkeypatch):
        # environment variables take precedence over .env, so this works in any environment
        monkeypatch.setenv("LLM_MODEL", "")
        monkeypatch.setenv("LLM_API_KEY", "")
        with pytest.raises(ConfigError):
            create_app()


class TestUpload:
    def test_recusa_arquivo_que_nao_e_pdf(self, client):
        resp = client.post(
            "/documents", files={"files": ("notas.txt", b"texto solto", "text/plain")}
        )
        assert resp.status_code == 400
        body = resp.json()
        assert body["error"]["code"] == "invalid_extension"
        assert body["error"]["message"] == "Only .pdf files are accepted."

    def test_recusa_tipo_mime_errado(self, client):
        pdf = make_pdf([["conteudo"]])
        resp = client.post(
            "/documents", files={"files": ("falso.pdf", pdf, "text/plain")}
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "invalid_mime"

    def test_recusa_arquivo_grande(self, tmp_path):
        settings = make_settings(tmp_path, max_upload_mb=1)
        app = create_app(
            settings,
            embedding_client=FakeEmbeddingClient(),
        )
        with TestClient(app) as big_client:
            resp = big_client.post(
                "/documents",
                files={"files": ("grande.pdf", b"%PDF" + b"x" * (1024 * 1024 + 10), "application/pdf")},
            )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "file_too_large"

    def test_upload_valido_cria_documento_e_processa(self, client, app_and_clients):
        app, fake_embedding = app_and_clients
        resp = _upload(client)
        assert resp.status_code == 201
        body = resp.json()
        assert body["documents"][0]["filename"] == "apostila.pdf"
        assert body["errors"] == []

        # background roda antes da resposta no TestClient
        documents = client.get("/documents").json()["documents"]
        assert documents[0]["status"] == "pronto"
        assert documents[0]["pages"] == 1
        assert documents[0]["chunk_count"] >= 1
        assert fake_embedding.calls  # embeddings gerados

    def test_upload_multiplo_com_um_arquivo_invalido(self, client):
        good = make_pdf([["conteudo valido sobre energia"]])
        resp = client.post(
            "/documents",
            files=[
                ("files", ("bom.pdf", good, "application/pdf")),
                ("files", ("ruim.txt", b"nada", "text/plain")),
            ],
        )
        assert resp.status_code == 201
        body = resp.json()
        assert len(body["documents"]) == 1
        assert body["errors"][0]["filename"] == "ruim.txt"


class TestDocumentos:
    def test_detalhe_documento(self, client):
        upload = _upload(client).json()
        doc_id = upload["documents"][0]["id"]
        resp = client.get(f"/documents/{doc_id}")
        assert resp.status_code == 200
        body = resp.json()
        assert body["document"]["status"] == "pronto"
        assert body["embedding_model"] == "fake-embedding"
        assert body["embedding_dimensions"] == 8

    def test_detalhe_de_documento_inexistente(self, client):
        resp = client.get("/documents/id-inexistente")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "not_found"

    def test_exclusao_remove_tudo(self, client, app_and_clients):
        app, _ = app_and_clients
        upload = _upload(client).json()
        doc_id = upload["documents"][0]["id"]
        database = app.state.database

        resp = client.delete(f"/documents/{doc_id}")
        assert resp.status_code == 200
        assert resp.json()["ok"] is True

        assert database.call(repo.get_document, doc_id) is None
        assert database.call(repo.list_chunks, doc_id) == []
        uploads = pathlib.Path(app.state.settings.upload_dir)
        assert not (uploads / f"{doc_id}.pdf").exists()

        assert client.get(f"/documents/{doc_id}").status_code == 404

    def test_reindexacao_dos_desatualizados(self, client, app_and_clients):
        app, fake_embedding = app_and_clients
        upload = _upload(client).json()
        doc_id = upload["documents"][0]["id"]
        database = app.state.database

        database.call(repo.mark_documents_outdated, [doc_id])
        resp = client.post("/documents/reindex", json={"todos": False})
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 1
        assert body["queued"][0]["id"] == doc_id

        documents = client.get("/documents").json()["documents"]
        assert documents[0]["status"] == "pronto"

    def test_reindexacao_sem_desatualizados(self, client):
        _upload(client)
        resp = client.post("/documents/reindex", json={})
        assert resp.status_code == 200
        assert resp.json()["total"] == 0


class TestChat:
    def test_chat_valida_corpo(self, client):
        resp = client.post("/chat", json={"question": ""})
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "validation_error"


class TestInfra:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["app"] == "Scholia"
        assert body["chat"]["model"] == "modelo-de-teste"
        assert body["chat"]["api_key_configured"] is True
        assert body["embeddings"]["profile"] == "none"
        assert body["documents"]["total"] == 0

    def test_swagger_docs(self, client):
        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").status_code == 200
        paths = client.get("/openapi.json").json()["paths"]
        for expected in ("/documents", "/documents/{document_id}", "/documents/reindex", "/chat", "/health"):
            assert expected in paths

    def test_pagina_inicial(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert '<html lang="en">' in resp.text
        assert "Scholia — study assistant" in resp.text
        assert "New chat" in resp.text
        assert "text/html" in resp.headers["content-type"]

    def test_estaticos(self, client):
        assert client.get("/static/css/style.css").status_code == 200
        response = client.get("/static/js/app.js")
        assert response.status_code == 200
        assert 'toLocaleString("en-US"' in response.text
        assert "`Sources (${sources.length})`" in response.text
        assert 'pronto: "Ready"' in response.text
        assert "STATUS_LABELS[doc.status] || doc.status" in response.text

    def test_formato_unico_de_erro(self, client):
        resp = client.get("/documents/nao-existe")
        body = resp.json()
        assert set(body.keys()) == {"error"}
        assert set(body["error"].keys()) == {"code", "message"}
