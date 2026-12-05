"""Validation of the OCR and vision settings."""

import pytest

from app.config import ConfigError, build_settings

BASE = dict(
    llm_base_url="http://localhost:8000/v1",
    llm_api_key="x",
    llm_model="modelo",
    embedding_base_url="http://localhost:11434/v1",
    embedding_api_key="ollama",
    embedding_model="embedding",
)


def test_visao_desligada_e_ocr_ligado_por_padrao():
    settings = build_settings(_env_file=None, **BASE)
    assert settings.vision_enabled is False
    assert settings.ocr_enabled is True


def test_visao_ligada_exige_url_modelo_e_chave():
    with pytest.raises(ConfigError) as exc:
        build_settings(_env_file=None, vision_enabled=True, **BASE)
    message = str(exc.value)
    assert "Invalid configuration. Fix the .env file:" in message
    assert "VISION_BASE_URL" in message
    assert "VISION_MODEL" in message
    assert "VISION_API_KEY" in message
    assert "VISION_ENABLED=true requires" in message


def test_visao_completa_e_valida():
    settings = build_settings(
        _env_file=None,
        vision_enabled=True,
        vision_base_url="https://openrouter.ai/api/v1/",
        vision_api_key="chave",
        vision_model="modelo-visao",
        **BASE,
    )
    assert settings.vision_base_url == "https://openrouter.ai/api/v1"


def test_escopo_invalido_e_recusado():
    with pytest.raises(ConfigError):
        build_settings(_env_file=None, vision_scope="tudo", **BASE)


def test_dpi_fora_da_faixa_e_recusado():
    with pytest.raises(ConfigError):
        build_settings(_env_file=None, ocr_dpi=10, **BASE)


def test_max_paginas_negativo_e_recusado():
    with pytest.raises(ConfigError):
        build_settings(_env_file=None, vision_max_pages=-1, **BASE)
