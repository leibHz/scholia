"""
Embedding profile tests: the exact format of each family.
"""

from __future__ import annotations

import pytest

from app.services.embedding_profiles import (
    E5Profile,
    EmbeddingProfile,
    NoneProfile,
    Qwen3Profile,
    get_profile,
)

TASK = "Given a question about study material, retrieve the passages that answer the question"


class TestQwen3Profile:
    def test_format_query_exato_com_instrucao(self):
        profile = Qwen3Profile(TASK)
        expected = f"Instruct: {TASK}\nQuery:O que é fotossíntese?"
        assert profile.format_query("O que é fotossíntese?") == expected

    def test_format_document_sem_prefixo(self):
        profile = Qwen3Profile(TASK)
        assert profile.format_document("A fotossíntese converte luz em energia.") == (
            "A fotossíntese converte luz em energia."
        )

    def test_a_diferenca_query_documento_existe(self):
        profile = Qwen3Profile(TASK)
        text = "mesmo texto"
        assert profile.format_query(text) != profile.format_document(text)

    def test_nome(self):
        assert Qwen3Profile(TASK).name == "qwen3"


class TestE5Profile:
    def test_format_query_com_prefixo_query(self):
        assert E5Profile().format_query("eficiência do painel") == "query: eficiência do painel"

    def test_format_document_com_prefixo_passage(self):
        assert E5Profile().format_document("a eficiência é de 47%") == "passage: a eficiência é de 47%"

    def test_prefixos_sao_diferentes(self):
        profile = E5Profile()
        assert profile.format_query("x") != profile.format_document("x")

    def test_nome(self):
        assert E5Profile().name == "e5"


class TestNoneProfile:
    def test_sem_prefixo_em_ambos(self):
        profile = NoneProfile()
        assert profile.format_query("consulta") == "consulta"
        assert profile.format_document("documento") == "documento"

    def test_nome(self):
        assert NoneProfile().name == "none"


class TestGetProfile:
    @pytest.mark.parametrize("name", ["qwen3", "e5", "none"])
    def test_fabrica_cada_perfil(self, name):
        profile = get_profile(name, TASK)
        assert profile.name == name
        assert isinstance(profile, EmbeddingProfile)

    def test_nome_invalido_levanta_erro(self):
        with pytest.raises(ValueError):
            get_profile("nemotron", TASK)

    def test_maiusculas_e_espacos_sao_aceitos(self):
        assert get_profile(" E5 ", TASK).name == "e5"

    def test_qwen3_usa_a_task(self):
        profile = get_profile("qwen3", "instrução customizada")
        assert "instrução customizada" in profile.format_query("pergunta")
