"""Pure rules for OCR and vision economy: no models, no network."""

from app.services.page_plan import compose_page_text, needs_ocr, vision_mode


class TestOcr:
    def test_ocr_so_roda_em_pagina_sem_texto(self):
        assert needs_ocr(has_text=False, ocr_enabled=True) is True
        assert needs_ocr(has_text=True, ocr_enabled=True) is False

    def test_ocr_desligado_nunca_roda(self):
        assert needs_ocr(has_text=False, ocr_enabled=False) is False


class TestVisaoEconomia:
    def test_visao_desligada_nunca_chama_modelo(self):
        assert vision_mode("text", True, vision_enabled=False, scope="all") is None
        assert vision_mode("none", False, vision_enabled=False, scope="figures") is None

    def test_escopo_figuras_so_paginas_com_texto_e_imagem(self):
        assert vision_mode("text", has_images=True, vision_enabled=True, scope="figures") == "figures"
        assert vision_mode("text", has_images=False, vision_enabled=True, scope="figures") is None

    def test_escopo_figuras_ignora_paginas_escaneadas(self):
        # a fully scanned page is one image, so there is no separate figure to describe
        assert vision_mode("ocr", has_images=True, vision_enabled=True, scope="figures") is None

    def test_escopo_all_descreve_todas_as_paginas_com_texto(self):
        assert vision_mode("text", has_images=False, vision_enabled=True, scope="all") == "figures"
        assert vision_mode("ocr", has_images=True, vision_enabled=True, scope="all") == "figures"

    def test_pagina_sem_texto_sempre_e_transcrita(self):
        assert vision_mode("none", has_images=False, vision_enabled=True, scope="figures") == "transcribe"
        assert vision_mode("none", has_images=True, vision_enabled=True, scope="figures") == "transcribe"


class TestComposicao:
    def test_junta_texto_e_figuras_com_rotulo(self):
        result = compose_page_text("Texto da aula.", "Gráfico de barras: 47%")
        assert result.startswith("Texto da aula.")
        assert "[Figures and charts on this page]" in result
        assert "Gráfico de barras: 47%" in result

    def test_sem_figuras_mantem_so_o_texto(self):
        assert compose_page_text("Só texto.", "") == "Só texto."

    def test_so_figuras_quando_nao_ha_texto(self):
        assert compose_page_text("", "Diagrama de blocos") == "Diagrama de blocos"
