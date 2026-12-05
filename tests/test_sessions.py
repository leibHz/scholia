"""
Session tests: persistence, document scope, history, and the session endpoints.

The chat agent itself needs a model, so these tests cover everything around it:
the service, the repositories, and the routes that fail before any model call.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import create_app
from app.db import repositories as repo
from app.schemas.common import AppError
from app.services.sessions import MAX_HISTORY_MESSAGES, SessionService, make_title
from tests.conftest import make_settings
from tests.helpers import FakeEmbeddingClient, make_pdf


def _add_document(database, doc_id, filename="a.pdf", status="pronto"):
    database.call(
        repo.insert_document,
        {
            "id": doc_id,
            "original_filename": filename,
            "stored_path": f"/tmp/{doc_id}.pdf",
            "size_bytes": 10,
            "pages": 1,
            "status": status,
            "error_message": None,
            "uploaded_at": "2026-11-29T00:00:00+00:00",
        },
    )


class TestTitulo:
    def test_titulo_curto_fica_igual(self):
        assert make_title("O que são polinômios?") == "O que são polinômios?"

    def test_titulo_colapsa_espacos_e_quebras_de_linha(self):
        assert make_title("  oi\n\n  tudo   bem? ") == "oi tudo bem?"

    def test_titulo_longo_e_cortado_em_palavra_inteira(self):
        title = make_title("palavra " * 30)
        assert title.endswith("...")
        assert len(title) <= 64
        assert " ..." not in title


class TestServico:
    def test_conversa_nova_usa_todos_os_documentos(self, database, run):
        service = SessionService(database)
        session = run(service.create())
        assert session["document_ids"] is None
        assert session["title"] is None
        assert session["message_count"] == 0

    def test_conversa_com_documentos_escolhidos(self, database, run):
        _add_document(database, "doc-a")
        _add_document(database, "doc-b")
        service = SessionService(database)
        session = run(service.create(document_ids=["doc-b", "doc-a", "doc-b"]))
        assert session["document_ids"] == ["doc-a", "doc-b"]  # no duplicates

    def test_documento_inexistente_e_recusado(self, database, run):
        service = SessionService(database)
        with pytest.raises(AppError) as exc:
            run(service.create(document_ids=["nao-existe"]))
        assert exc.value.status_code == 422
        assert exc.value.code == "unknown_document"

    def test_salvar_troca_define_titulo_e_guarda_fontes(self, database, run):
        service = SessionService(database)
        session = run(service.create())
        sources = [{"document_id": "d", "file": "a.pdf", "page": 3, "text": "trecho", "score": 0.5}]

        title = run(service.save_exchange(session["id"], "O que é um polinômio?", "É uma soma [a.pdf, p. 3].", sources))
        assert title == "O que é um polinômio?"

        messages = run(service.messages(session["id"]))
        assert [m["role"] for m in messages] == ["user", "assistant"]
        assert messages[0]["sources"] == []
        assert messages[1]["sources"] == sources

    def test_titulo_nao_muda_na_segunda_troca(self, database, run):
        service = SessionService(database)
        session = run(service.create())
        run(service.save_exchange(session["id"], "primeira pergunta", "resposta", []))
        title = run(service.save_exchange(session["id"], "segunda pergunta", "resposta", []))
        assert title == "primeira pergunta"

    def test_titulo_dado_na_criacao_e_mantido(self, database, run):
        service = SessionService(database)
        session = run(service.create(title="Revisão de prova"))
        title = run(service.save_exchange(session["id"], "alguma pergunta", "resposta", []))
        assert title == "Revisão de prova"

    def test_historico_traz_so_as_ultimas_mensagens_em_ordem(self, database, run):
        service = SessionService(database)
        session = run(service.create())
        for i in range(8):  # 16 messages
            run(service.save_exchange(session["id"], f"pergunta {i}", f"resposta {i}", []))
        history = run(service.history(session["id"]))
        assert len(history) == MAX_HISTORY_MESSAGES
        assert history[0] == {"role": "user", "content": "pergunta 3"}
        assert history[-1] == {"role": "assistant", "content": "resposta 7"}

    def test_salvar_em_conversa_apagada_devolve_none(self, database, run):
        service = SessionService(database)
        session = run(service.create())
        run(service.delete(session["id"]))
        assert run(service.save_exchange(session["id"], "oi", "olá", [])) is None

    def test_lista_so_tem_conversas_com_mensagens_mais_recentes_primeiro(self, database, run):
        service = SessionService(database)
        vazia = run(service.create())
        antiga = run(service.create())
        recente = run(service.create())
        run(service.save_exchange(antiga["id"], "antiga", "r", []))
        run(service.save_exchange(recente["id"], "recente", "r", []))
        ids = [s["id"] for s in run(service.list())]
        assert ids == [recente["id"], antiga["id"]]
        assert vazia["id"] not in ids

    def test_conversa_vazia_antiga_e_removida_na_limpeza(self, database, run):
        service = SessionService(database)
        vazia = run(service.create())
        com_troca = run(service.create())
        run(service.save_exchange(com_troca["id"], "oi", "olá", []))

        assert run(service.purge_empty()) == 0  # both are recent: nothing is removed

        database.call(
            lambda conn: conn.execute(
                "UPDATE sessions SET created_at = '2020-01-01T00:00:00+00:00'"
            )
        )
        assert run(service.purge_empty()) == 1  # only the one without messages
        assert run(service.delete(vazia["id"])) is False
        assert run(service.get(com_troca["id"]))["id"] == com_troca["id"]

    def test_apagar_conversa_remove_mensagens(self, database, run):
        service = SessionService(database)
        session = run(service.create())
        run(service.save_exchange(session["id"], "oi", "olá", []))
        assert run(service.delete(session["id"])) is True
        count = database.call(lambda conn: conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0])
        assert count == 0

    def test_apagar_documento_tira_ele_do_escopo(self, database, run):
        _add_document(database, "doc-a")
        _add_document(database, "doc-b")
        service = SessionService(database)
        session = run(service.create(document_ids=["doc-a", "doc-b"]))
        database.call(lambda conn: conn.execute("DELETE FROM documents WHERE id = 'doc-a'"))
        assert run(service.get(session["id"]))["document_ids"] == ["doc-b"]

    def test_apagar_o_ultimo_documento_deixa_escopo_vazio_e_nao_vira_todos(self, database, run):
        _add_document(database, "doc-a")
        service = SessionService(database)
        session = run(service.create(document_ids=["doc-a"]))
        database.call(lambda conn: conn.execute("DELETE FROM documents WHERE id = 'doc-a'"))
        assert run(service.get(session["id"]))["document_ids"] == []

    def test_atualizar_escopo_e_titulo_separadamente(self, database, run):
        _add_document(database, "doc-a")
        _add_document(database, "doc-b")
        service = SessionService(database)
        session = run(service.create(title="Original"))

        updated = run(service.update(session["id"], document_ids=["doc-b"]))
        assert updated["document_ids"] == ["doc-b"]
        assert updated["title"] == "Original"  # title not sent, so unchanged

        updated = run(service.update(session["id"], title="Novo"))
        assert updated["title"] == "Novo"
        assert updated["document_ids"] == ["doc-b"]  # scope not sent, so unchanged

        updated = run(service.update(session["id"], document_ids=None))
        assert updated["document_ids"] is None  # null goes back to all documents


class TestEndpoints:
    @pytest.fixture
    def client(self, tmp_path):
        app = create_app(
            make_settings(tmp_path), embedding_client=FakeEmbeddingClient(dims=8, profile_name="none")
        )
        with TestClient(app) as client:
            yield client

    def _upload(self, client, name="apostila.pdf"):
        response = client.post(
            "/documents",
            files={"files": (name, make_pdf([["Conteudo sobre energia solar."]]), "application/pdf")},
        )
        assert response.status_code == 201
        return response.json()["documents"][0]["id"]

    def test_criar_listar_e_abrir(self, client):
        created = client.post("/sessions", json={}).json()["session"]
        assert created["document_ids"] is None
        # a session with no saved message does not show up in the list
        assert client.get("/sessions").json() == {"sessions": [], "total": 0}

        opened = client.get(f"/sessions/{created['id']}").json()
        assert opened["session"]["id"] == created["id"]
        assert opened["messages"] == []

    def test_escopo_na_criacao_e_no_patch(self, client):
        doc_a = self._upload(client, "a.pdf")
        doc_b = self._upload(client, "b.pdf")

        created = client.post("/sessions", json={"document_ids": [doc_a]}).json()["session"]
        assert created["document_ids"] == [doc_a]

        patched = client.patch(f"/sessions/{created['id']}", json={"document_ids": [doc_a, doc_b]})
        assert sorted(patched.json()["session"]["document_ids"]) == sorted([doc_a, doc_b])

        back_to_all = client.patch(f"/sessions/{created['id']}", json={"document_ids": None})
        assert back_to_all.json()["session"]["document_ids"] is None

    def test_patch_rename(self, client):
        created = client.post("/sessions", json={}).json()["session"]
        renamed = client.patch(f"/sessions/{created['id']}", json={"title": "Prova de álgebra"})
        assert renamed.json()["session"]["title"] == "Prova de álgebra"

    def test_patch_sem_campos_e_titulo_nulo_sao_recusados(self, client):
        created = client.post("/sessions", json={}).json()["session"]
        empty = client.patch(f"/sessions/{created['id']}", json={})
        assert empty.status_code == 422
        assert empty.json()["error"]["code"] == "nothing_to_update"
        null_title = client.patch(f"/sessions/{created['id']}", json={"title": None})
        assert null_title.status_code == 422

    def test_escopo_com_documento_inexistente_e_recusado(self, client):
        response = client.post("/sessions", json={"document_ids": ["nao-existe"]})
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "unknown_document"
        assert response.json()["error"]["message"] == "Document not found: nao-existe."

    def test_conversa_inexistente_da_404_em_todas_as_rotas(self, client):
        assert client.get("/sessions/nao-existe").status_code == 404
        assert client.patch("/sessions/nao-existe", json={"title": "x"}).status_code == 404
        assert client.delete("/sessions/nao-existe").status_code == 404

    def test_excluir_conversa(self, client):
        created = client.post("/sessions", json={}).json()["session"]
        assert client.delete(f"/sessions/{created['id']}").json() == {"ok": True}
        assert client.get(f"/sessions/{created['id']}").status_code == 404

    def test_chat_com_conversa_inexistente_da_404_antes_de_chamar_o_modelo(self, client):
        response = client.post("/chat", json={"question": "oi", "session_id": "nao-existe"})
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "not_found"

    def test_chat_com_escopo_vazio_da_409_antes_de_chamar_o_modelo(self, client):
        created = client.post("/sessions", json={"document_ids": []}).json()["session"]
        response = client.post("/chat", json={"question": "oi", "session_id": created["id"]})
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "empty_scope"
