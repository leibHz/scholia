"""Page extraction with real pypdf, real page rendering and real OCR (no remote models).

The OCR tests are skipped when rapidocr is not installed.
"""

from __future__ import annotations

import asyncio

import pytest
from PIL import Image, ImageDraw, ImageFont

from app.services import pdf_loader
from app.services.page_extraction import PageExtractor
from tests.helpers import make_pdf


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def _scanned_pdf(path, text: str):
    """A PDF whose only content is an image of the text (like a scanned apostila)."""
    image = Image.new("RGB", (1200, 400), "white")
    ImageDraw.Draw(image).text((60, 150), text, fill="black", font=_font(64))
    image.save(path, "PDF", resolution=100.0)
    return path


def _run(coro):
    return asyncio.run(coro)


class TestSemOcr:
    def test_pagina_escaneada_fica_sem_texto_e_e_reportada(self, tmp_path):
        pdf = _scanned_pdf(tmp_path / "scan.pdf", "Eficiencia 47")
        pages = pdf_loader.extract_pages(pdf)
        result = _run(PageExtractor(ocr_enabled=False).extract(pdf, pages))
        assert result.texts == []
        assert result.report["without_text"] == [1]
        assert result.report["from_ocr"] == 0

    def test_imagens_sao_detectadas_na_pagina(self, tmp_path):
        pdf = _scanned_pdf(tmp_path / "scan.pdf", "Teste")
        pages = pdf_loader.extract_pages(pdf)
        assert pages[0].has_images is True

    def test_pdf_com_texto_nao_marca_imagens(self, tmp_path):
        pdf = tmp_path / "texto.pdf"
        pdf.write_bytes(make_pdf([["texto selecionavel da aula"]]))
        pages = pdf_loader.extract_pages(pdf)
        result = _run(PageExtractor(ocr_enabled=False).extract(pdf, pages))
        assert result.report["from_text"] == 1
        assert result.report["without_text"] == []


class TestComOcrReal:
    @pytest.fixture
    def ocr(self):
        pytest.importorskip("rapidocr")
        pytest.importorskip("pypdfium2")
        from app.services.ocr import OcrEngine

        return OcrEngine()

    def test_pagina_escaneada_vira_texto_por_ocr(self, tmp_path, ocr):
        pdf = _scanned_pdf(tmp_path / "scan.pdf", "Eficiencia 47")
        pages = pdf_loader.extract_pages(pdf)
        extractor = PageExtractor(ocr=ocr, ocr_enabled=True, ocr_dpi=200)
        result = _run(extractor.extract(pdf, pages))
        assert result.report["from_ocr"] == 1
        assert result.report["without_text"] == []
        assert "47" in result.texts[0][1]

    def test_pagina_com_texto_nao_chama_ocr(self, tmp_path, ocr):
        pdf = tmp_path / "texto.pdf"
        pdf.write_bytes(make_pdf([["texto selecionavel da aula"]]))
        pages = pdf_loader.extract_pages(pdf)
        result = _run(PageExtractor(ocr=ocr, ocr_enabled=True).extract(pdf, pages))
        assert result.report["from_ocr"] == 0
        assert result.report["from_text"] == 1


class TestVisaoIndisponivel:
    def test_visao_fora_do_ar_nao_derruba_documento_e_para_apos_3_erros(self, tmp_path):
        pytest.importorskip("rapidocr")
        pytest.importorskip("pypdfium2")
        from app.services.ocr import OcrEngine
        from app.services.vision import VisionClient

        # 5 scanned pages; the address does not answer, so every vision call fails
        pages_img = [Image.new("RGB", (1200, 400), "white") for _ in range(5)]
        for number, image in enumerate(pages_img, start=1):
            ImageDraw.Draw(image).text((60, 150), f"Pagina {number} 47", fill="black", font=_font(64))
        pdf = tmp_path / "scans.pdf"
        pages_img[0].save(pdf, "PDF", resolution=100.0, save_all=True, append_images=pages_img[1:])

        vision = VisionClient(
            base_url="http://127.0.0.1:9/v1", api_key="x", model="m", timeout=2, max_retries=0
        )
        extractor = PageExtractor(
            ocr=OcrEngine(), vision=vision, ocr_enabled=True, vision_scope="all"
        )
        pages = pdf_loader.extract_pages(pdf)
        result = _run(extractor.extract(pdf, pages))

        report = result.report
        assert report["from_ocr"] == 5  # the text came from OCR, even without vision
        assert len(result.texts) == 5  # the document is still usable
        assert report["vision_errors"] == 3  # parou depois de 3 falhas seguidas
        assert report["vision_calls"] == 3
        assert any("vision" in warning.lower() for warning in report["warnings"])
        _run(vision.aclose())


class TestPelaApi:
    def test_relatorio_de_extracao_aparece_no_detalhe_do_documento(self, tmp_path):
        pytest.importorskip("rapidocr")
        pytest.importorskip("pypdfium2")
        from fastapi.testclient import TestClient

        from app import create_app
        from tests.conftest import make_settings
        from tests.helpers import FakeEmbeddingClient

        pdf_path = _scanned_pdf(tmp_path / "scan.pdf", "Eficiencia 47")
        settings = make_settings(tmp_path, ocr_enabled=True)
        app = create_app(settings, embedding_client=FakeEmbeddingClient(dims=8, profile_name="none"))

        with TestClient(app) as client:
            upload = client.post(
                "/documents",
                files={"files": ("scan.pdf", pdf_path.read_bytes(), "application/pdf")},
            )
            assert upload.status_code == 201
            doc_id = upload.json()["documents"][0]["id"]

            detail = client.get(f"/documents/{doc_id}").json()["document"]
            assert detail["status"] == "pronto"
            assert detail["extraction"]["from_ocr"] == 1
            assert detail["extraction"]["without_text"] == []
