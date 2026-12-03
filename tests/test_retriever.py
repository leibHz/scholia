"""
Retriever tests: similarity order, TOP_K, and exclusion of documents that are not ready.
"""

from __future__ import annotations

import numpy as np

from app.db import repositories as repo
from app.services.embedding_client import normalize_vector
from app.services.retriever import Retriever
from tests.helpers import FakeEmbeddingClient, normalized_blob


def _add_document(database, doc_id, filename, status="pronto"):
    database.call(
        repo.insert_document,
        {
            "id": doc_id,
            "original_filename": filename,
            "stored_path": f"/tmp/{doc_id}.pdf",
            "size_bytes": 1234,
            "pages": 1,
            "status": status,
            "error_message": None,
            "uploaded_at": "2026-11-29T00:00:00+00:00",
        },
    )


def _add_chunk(database, client, doc_id, text, page=1, position=0, dims=None, model="fake-embedding"):
    vector = client.vector_for(text)
    if dims is not None:
        vector = vector[:dims]  # simulates a vector of another dimension
    database.call(
        repo.insert_chunk,
        {
            "document_id": doc_id,
            "page": page,
            "position": position,
            "text": text,
            "embedding": normalize_vector(np.asarray(vector, dtype=np.float32)).tobytes(),
            "embedding_model": model,
            "embedding_dimensions": int(np.asarray(vector).shape[0]),
            "embedding_profile": "none",
        },
    )


class TestOrdemETopK:
    def test_ordena_por_similaridade_de_cosseno(self, database, fake_embedding, run):
        _add_document(database, "doc-gato", "gatos.pdf")
        _add_document(database, "doc-cachorro", "cachorros.pdf")
        _add_document(database, "doc-jardim", "jardins.pdf")
        _add_chunk(database, fake_embedding, "doc-gato", "o gato miada à noite")
        _add_chunk(database, fake_embedding, "doc-cachorro", "o cachorro late no portão")
        _add_chunk(database, fake_embedding, "doc-jardim", "as rosas florescem na primavera")

        retriever = Retriever(database, fake_embedding, top_k=3)
        results = run(retriever.search("pergunta sobre gato e miado"))

        assert results
        assert results[0].filename == "gatos.pdf"
        assert results[0].page == 1
        assert "gato" in results[0].text
        scores = [source.score for source in results]
        assert scores == sorted(scores, reverse=True)
        for source in results:
            assert -1.0 <= source.score <= 1.0  # cosseno

    def test_respeita_top_k(self, database, fake_embedding, run):
        _add_document(database, "doc", "varios.pdf")
        texts = ["cavalo animal", "cavalo raça", "cavalo selagem", "cavalo marcha", "cavalo pêlo", "cavalo idade"]
        for i, text in enumerate(texts):
            _add_chunk(database, fake_embedding, "doc", text, page=1, position=i)

        retriever = Retriever(database, fake_embedding, top_k=2)
        results = run(retriever.search("cavalo"))
        assert len(results) == 2

    def test_sem_documentos_retorna_vazio_sem_chamar_embeddings(self, database, fake_embedding, run):
        retriever = Retriever(database, fake_embedding, top_k=5)
        assert run(retriever.search("qualquer coisa")) == []
        assert fake_embedding.calls == []  # no embedding call was made

    def test_filtro_por_documento_especifico(self, database, fake_embedding, run):
        _add_document(database, "doc-a", "a.pdf")
        _add_document(database, "doc-b", "b.pdf")
        _add_chunk(database, fake_embedding, "doc-a", "cavalo animal")
        _add_chunk(database, fake_embedding, "doc-b", "cavalo animal diferente")

        retriever = Retriever(database, fake_embedding, top_k=5)
        results = run(retriever.search("cavalo", document_id="doc-b"))
        assert [source.document_id for source in results] == ["doc-b"]


class TestExclusoes:
    def test_ignora_documento_desatualizado(self, database, fake_embedding, run):
        _add_document(database, "doc-ok", "ok.pdf")
        _add_document(database, "doc-velho", "velho.pdf", status="desatualizado")
        _add_chunk(database, fake_embedding, "doc-ok", "cavalo animal")
        _add_chunk(database, fake_embedding, "doc-velho", "cavalo animal idêntico")

        retriever = Retriever(database, fake_embedding, top_k=5)
        results = run(retriever.search("cavalo"))
        assert [source.document_id for source in results] == ["doc-ok"]

    def test_ignora_documento_com_erro_e_processando(self, database, fake_embedding, run):
        _add_document(database, "doc-ok", "ok.pdf")
        _add_document(database, "doc-erro", "erro.pdf", status="erro")
        _add_document(database, "doc-proc", "proc.pdf", status="processando")
        _add_chunk(database, fake_embedding, "doc-ok", "cavalo animal")
        _add_chunk(database, fake_embedding, "doc-erro", "cavalo animal")
        _add_chunk(database, fake_embedding, "doc-proc", "cavalo animal")

        retriever = Retriever(database, fake_embedding, top_k=5)
        results = run(retriever.search("cavalo"))
        assert [source.document_id for source in results] == ["doc-ok"]

    def test_dimensao_diferente_marca_documento_como_desatualizado(self, database, fake_embedding, run):
        _add_document(database, "doc-4d", "velho4d.pdf")
        _add_chunk(database, fake_embedding, "doc-4d", "cavalo animal", dims=4)

        retriever = Retriever(database, fake_embedding, top_k=5)
        results = run(retriever.search("cavalo"))
        assert results == []

        row = database.call(repo.get_document, "doc-4d")
        assert row["status"] == "desatualizado"

    def test_documento_reindexado_com_vetores_normais_retorna_cosseno(self, database, fake_embedding, run):
        """With vectors normalized at ingestion (a pipeline guarantee),
        the dot product is the cosine similarity, in [-1, 1]."""
        _add_document(database, "doc", "doc.pdf")
        _add_chunk(database, fake_embedding, "doc", "cavalo animal")

        retriever = Retriever(database, fake_embedding, top_k=5)
        results = run(retriever.search("cavalo animal"))
        assert results
        assert abs(results[0].score - 1.0) < 1e-5  # identical text -> cosine 1


class TestEscopoDeDocumentos:
    """The session's document set limits the search, and the model cannot widen it."""

    def _setup(self, database, fake_embedding):
        for doc_id, filename in (("doc-a", "a.pdf"), ("doc-b", "b.pdf"), ("doc-c", "c.pdf")):
            _add_document(database, doc_id, filename)
            _add_chunk(database, fake_embedding, doc_id, f"cavalo animal {doc_id}")
        return Retriever(database, fake_embedding, top_k=10)

    def test_busca_so_nos_documentos_do_escopo(self, database, fake_embedding, run):
        retriever = self._setup(database, fake_embedding)
        results = run(retriever.search("cavalo", document_ids=["doc-a", "doc-c"]))
        assert {source.document_id for source in results} == {"doc-a", "doc-c"}

    def test_escopo_none_usa_todos_os_documentos(self, database, fake_embedding, run):
        retriever = self._setup(database, fake_embedding)
        results = run(retriever.search("cavalo", document_ids=None))
        assert {source.document_id for source in results} == {"doc-a", "doc-b", "doc-c"}

    def test_escopo_vazio_nao_busca_nem_chama_embeddings(self, database, fake_embedding, run):
        retriever = self._setup(database, fake_embedding)
        assert run(retriever.search("cavalo", document_ids=[])) == []
        assert fake_embedding.calls == []

    def test_documento_pedido_pelo_modelo_dentro_do_escopo(self, database, fake_embedding, run):
        retriever = self._setup(database, fake_embedding)
        results = run(retriever.search("cavalo", document_id="doc-a", document_ids=["doc-a", "doc-b"]))
        assert [source.document_id for source in results] == ["doc-a"]

    def test_documento_pedido_pelo_modelo_fora_do_escopo_e_ignorado(
        self, database, fake_embedding, run
    ):
        retriever = self._setup(database, fake_embedding)
        # the model asks for doc-c, but the session only allows doc-a and doc-b
        results = run(retriever.search("cavalo", document_id="doc-c", document_ids=["doc-a", "doc-b"]))
        assert results == []
        assert fake_embedding.calls == []
