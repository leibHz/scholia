"""
Chunker tests: size, overlap, pages, and empty chunks.
"""

from __future__ import annotations

import pytest

from app.services.chunker import Chunk, chunk_pages, split_page_text


def make_text(length: int) -> str:
    """Text where each position is distinguishable (each character = position mod 10)."""
    return "".join(str(i % 10) for i in range(length))


class TestSplitPageText:
    def test_texto_menor_que_chunk_vira_um_chunk_unico(self):
        assert split_page_text(make_text(300), 800, 120) == [make_text(300)]

    def test_respeita_chunk_size_e_overlap_exatos(self):
        text = make_text(1000)
        chunks = split_page_text(text, 800, 120)
        assert len(chunks) == 2
        assert len(chunks[0]) == 800
        assert chunks[1] == text[680:1000]
        # exact overlap between consecutive chunks
        assert chunks[0][680:] == chunks[1][:120]

    def test_ultimo_chunk_pode_ser_curto(self):
        chunks = split_page_text(make_text(801), 800, 120)
        assert len(chunks) == 2
        assert len(chunks[1]) == 121

    def test_texto_vazio_ou_so_espaco_nao_gera_chunk(self):
        assert split_page_text("", 800, 120) == []
        assert split_page_text("   \n\t  ", 800, 120) == []

    def test_nunca_gera_chunk_vazio_ou_de_espacos(self):
        text = "texto util" + " " * 900
        chunks = split_page_text(text, 800, 120)
        assert chunks
        assert all(chunk.strip() for chunk in chunks)

    def test_overlap_maior_ou_igual_ao_tamanho_e_invalido(self):
        with pytest.raises(ValueError):
            split_page_text("abc", 100, 100)
        with pytest.raises(ValueError):
            split_page_text("abc", 100, 150)

    def test_chunk_size_invalido_tem_mensagem_em_ingles(self):
        with pytest.raises(ValueError, match="^chunk_size must be positive$"):
            split_page_text("abc", 0, 0)

    def test_overlap_invalido_tem_mensagem_em_ingles(self):
        with pytest.raises(
            ValueError, match="^overlap must satisfy 0 <= overlap < chunk_size$"
        ):
            split_page_text("abc", 100, 100)

    def test_muitos_chunks_conservam_sobreposicao(self):
        text = make_text(5000)
        chunks = split_page_text(text, 800, 120)
        assert len(chunks) >= 6
        for previous, following in zip(chunks, chunks[1:]):
            if len(previous) == 800 and len(following) >= 120:
                assert previous[680:] == following[:120]

    def test_recupera_todo_o_texto(self):
        text = make_text(2000)
        chunks = split_page_text(text, 800, 120)
        reunited = chunks[0] + chunks[-1]
        # the first chunk runs from 0 to 800; the last one contains the end of the text
        assert reunited.startswith(text[:800])
        assert reunited.endswith(text[-1])


class TestChunkPages:
    def test_chunks_nunca_cruzam_paginas(self):
        page1 = make_text(1000)
        page2 = "B" + make_text(999)
        chunks = chunk_pages([(1, page1), (2, page2)], 800, 120)
        assert len(chunks) == 4  # 2 per page
        for chunk in chunks:
            if chunk.page == 1:
                assert chunk.text in page1
            else:
                assert chunk.page == 2
                assert chunk.text in page2

    def test_pagina_vazia_nao_gera_chunks(self):
        chunks = chunk_pages([(1, "conteúdo"), (2, "  "), (3, "mais conteúdo")], 800, 120)
        assert [chunk.page for chunk in chunks] == [1, 3]

    def test_posicoes_sao_sequenciais_no_documento(self):
        chunks = chunk_pages([(1, make_text(900)), (2, make_text(1700))], 800, 120)
        assert [chunk.position for chunk in chunks] == list(range(len(chunks)))
        assert all(isinstance(chunk, Chunk) for chunk in chunks)

    def test_citacao_por_pagina_fica_exata(self):
        pages = [(1, "página um"), (2, "página dois")]
        chunks = chunk_pages(pages, 800, 120)
        page_of = {chunk.text: chunk.page for chunk in chunks}
        assert page_of["página um"] == 1
        assert page_of["página dois"] == 2
