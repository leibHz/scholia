"""
Shared fixtures: test settings, a temporary database, and fake embeddings.
"""

from __future__ import annotations

import asyncio

import pytest

from app.config import Settings
from app.db.connection import Database
from tests.helpers import FakeEmbeddingClient

TASK = "Given a question about study material, retrieve the passages that answer the question"


def make_settings(tmp_path, **overrides) -> Settings:
    defaults = dict(
        llm_base_url="http://localhost:8000/v1",
        llm_api_key="chave-de-teste",
        llm_model="modelo-de-teste",
        embedding_base_url="http://localhost:11434/v1",
        embedding_api_key="ollama",
        embedding_model="fake-embedding",
        embedding_profile="none",
        embedding_task=TASK,
        embedding_dimensions=8,
        embedding_batch_size=32,
        ocr_enabled=False,
        vision_enabled=False,
        chunk_size=800,
        chunk_overlap=120,
        top_k=5,
        max_upload_mb=20,
        database_path=str(tmp_path / "app.db"),
        upload_dir=str(tmp_path / "uploads"),
    )
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def database(tmp_path):
    db = Database(tmp_path / "app.db")
    db.init_schema()
    return db


@pytest.fixture
def fake_embedding():
    return FakeEmbeddingClient(dims=8, profile_name="none")


@pytest.fixture
def run():
    """Synchronous runner for coroutines in unit tests."""
    return asyncio.run
