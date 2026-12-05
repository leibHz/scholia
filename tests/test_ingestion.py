"""
Ingestion tests with a fake embedding client: the full pipeline end to end,
reprocessing, and reindexing.
"""

from __future__ import annotations

import numpy as np

from app.db import repositories as repo
from app.services.ingestion import IngestionService, SCANNED_PDF_MESSAGE
from tests.helpers import FakeEmbeddingClient, make_pdf


def make_service(database, client, tmp_path, chunk_size=800, chunk_overlap=120):
    return IngestionService(
        database,
        client,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        upload_dir=tmp_path / "uploads",
        settings=None,
    )


class TestIngestaoBemSucedida:
    def test_documento_fica_pronto_com_chunks_e_vetores(self, database, fake_embedding, run, tmp_path):
        service = make_service(database, fake_embedding, tmp_path)
        content = make_pdf([["A eficiencia do painel e de 47 por cento em laboratorio."]])

        record = run(service.save_upload(content, "apostila.pdf"))
        assert record["status"] == "processando"
        assert (tmp_path / "uploads" / f"{record['id']}.pdf").exists()

        run(service.process_document(record["id"]))

        row = database.call(repo.get_document, record["id"])
        assert row["status"] == "pronto"
        assert row["pages"] == 1
        assert row["error_message"] is None

        chunks = database.call(repo.list_chunks, record["id"])
        assert len(chunks) == 1
        chunk = chunks[0]
        assert chunk["page"] == 1
        assert chunk["position"] == 0
        assert "eficiencia" in chunk["text"]
        assert chunk["embedding_model"] == "fake-embedding"
        assert chunk["embedding_profile"] == "none"
        assert chunk["embedding_dimensions"] == 8

        vector = np.frombuffer(chunk["embedding"], dtype=np.float32)
        assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-5  # normalizado

    def test_chunks_nunca_cruzam_paginas(self, database, fake_embedding, run, tmp_path):
        service = make_service(database, fake_embedding, tmp_path, chunk_size=80, chunk_overlap=20)
        page1 = " ".join(f"alfa{i}" for i in range(30))
        page2 = " ".join(f"beta{i}" for i in range(30))
        content = make_pdf([[line for line in _wrap(page1, 60)], [line for line in _wrap(page2, 60)]])

        record = run(service.save_upload(content, "duas_paginas.pdf"))
        run(service.process_document(record["id"]))

        row = database.call(repo.get_document, record["id"])
        assert row["pages"] == 2
        assert row["status"] == "pronto"

        chunks = database.call(repo.list_chunks, record["id"])
        assert len(chunks) > 2
        for chunk in chunks:
            if chunk["page"] == 1:
                assert "alfa" in chunk["text"] and "beta" not in chunk["text"]
            else:
                assert chunk["page"] == 2
                assert "beta" in chunk["text"] and "alfa" not in chunk["text"]

    def test_reingestao_regera_os_vetores(self, database, fake_embedding, run, tmp_path):
        service = make_service(database, fake_embedding, tmp_path)
        content = make_pdf([["conteudo sobre energia solar fotovoltaica"]])
        record = run(service.save_upload(content, "doc.pdf"))
        run(service.process_document(record["id"]))

        fake_embedding.model = "novo-modelo"  # trocou o modelo de embedding
        run(service.process_document(record["id"]))

        chunks = database.call(repo.list_chunks, record["id"])
        assert chunks[0]["embedding_model"] == "novo-modelo"
        row = database.call(repo.get_document, record["id"])
        assert row["status"] == "pronto"


class TestFalhas:
    def test_falha_no_meio_deixa_erro_e_nenhum_chunk(self, database, run, tmp_path):
        client = FakeEmbeddingClient()

        async def fail_documents(*args, **kwargs):
            raise RuntimeError("Synthetic ingestion failure")

        client.embed_documents = fail_documents
        service = make_service(database, client, tmp_path, chunk_size=60, chunk_overlap=10)
        page = ["parte boa do texto"] + [f"linha {i} EXPLODIR" for i in range(5)]
        content = make_pdf([page])

        record = run(service.save_upload(content, "quebrado.pdf"))
        run(service.process_document(record["id"]))

        row = database.call(repo.get_document, record["id"])
        assert row["status"] == "erro"
        assert row["error_message"] == "Processing failed: Synthetic ingestion failure"
        chunks = database.call(repo.list_chunks, record["id"])
        assert chunks == []  # transaction: no partial data was left in the database

    def test_pdf_escaneado_sem_texto(self, database, fake_embedding, run, tmp_path):
        service = make_service(database, fake_embedding, tmp_path)
        content = make_pdf([[]])  # page without text

        record = run(service.save_upload(content, "escaneado.pdf"))
        run(service.process_document(record["id"]))

        row = database.call(repo.get_document, record["id"])
        assert row["status"] == "erro"
        assert row["error_message"] == (
            "This PDF has no extractable text, even with OCR. Use a PDF with selectable "
            "text or check that OCR is enabled (OCR_ENABLED=true)."
        )
        assert row["error_message"] == SCANNED_PDF_MESSAGE
        assert database.call(repo.list_chunks, record["id"]) == []

    def test_exclusao_remove_arquivo_chunks_e_registro(self, database, fake_embedding, run, tmp_path):
        service = make_service(database, fake_embedding, tmp_path)
        content = make_pdf([["texto para indexar sobre cavalos"]])
        record = run(service.save_upload(content, "para-apagar.pdf"))
        run(service.process_document(record["id"]))
        doc_id = record["id"]
        stored = tmp_path / "uploads" / f"{doc_id}.pdf"
        assert stored.exists()

        assert run(service.delete_document(doc_id)) is True
        assert database.call(repo.get_document, doc_id) is None
        assert database.call(repo.list_chunks, doc_id) == []
        assert not stored.exists()
        assert run(service.delete_document(doc_id)) is False


class TestControleDeReindexacao:
    def test_troca_de_modelo_marca_desatualizado(self, database, fake_embedding, run, tmp_path):
        service = make_service(database, fake_embedding, tmp_path)
        content = make_pdf([["energia solar fotovoltaica"]])
        record = run(service.save_upload(content, "doc.pdf"))
        run(service.process_document(record["id"]))
        doc_id = record["id"]

        # modelo de embeddings mudou -> desatualizado
        outdated = database.call(repo.sync_stale_documents, "outro-modelo", "none", None)
        assert outdated == [doc_id]
        assert database.call(repo.get_document, doc_id)["status"] == "desatualizado"

        # reindexing brings the document back to ready
        targets = run(service.reindex())
        assert [doc["id"] for doc in targets] == [doc_id]
        run(service.process_document(doc_id))
        assert database.call(repo.get_document, doc_id)["status"] == "pronto"

    def test_voltar_a_configuracao_original_restaura_pronto(self, database, fake_embedding, run, tmp_path):
        service = make_service(database, fake_embedding, tmp_path)
        content = make_pdf([["energia eolica"]])
        record = run(service.save_upload(content, "doc.pdf"))
        run(service.process_document(record["id"]))
        doc_id = record["id"]

        database.call(repo.sync_stale_documents, "outro-modelo", "none", None)
        assert database.call(repo.get_document, doc_id)["status"] == "desatualizado"

        # the user went back to the original model: the old vectors are valid again
        database.call(repo.sync_stale_documents, "fake-embedding", "none", None)
        assert database.call(repo.get_document, doc_id)["status"] == "pronto"

    def test_dimensao_configurada_divergente_marca_desatualizado(self, database, fake_embedding, run, tmp_path):
        service = make_service(database, fake_embedding, tmp_path)
        content = make_pdf([["energia solar"]])
        record = run(service.save_upload(content, "doc.pdf"))
        run(service.process_document(record["id"]))
        doc_id = record["id"]

        outdated = database.call(repo.sync_stale_documents, "fake-embedding", "none", 512)
        assert outdated == [doc_id]
        assert database.call(repo.get_document, doc_id)["status"] == "desatualizado"


def _wrap(text: str, width: int) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines
