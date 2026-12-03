"""
OpenAI-compatible embedding client (AsyncOpenAI, in batches).

Applies the embedding profile (format_query / format_document) before sending,
never generates one vector at a time (batches of EMBEDDING_BATCH_SIZE), and
sends EMBEDDING_DIMENSIONS only when it is configured. If the server rejects
the parameter, the error is logged and the client continues without it.
"""

from __future__ import annotations

import logging
from typing import Awaitable, Callable, Optional, Sequence

import numpy as np
import openai
from openai import AsyncOpenAI

from app.services.embedding_profiles import EmbeddingProfile

log = logging.getLogger("scholia.embeddings")


class EmbeddingProviderError(Exception):
    """Embedding provider unavailable, invalid key, or unexpected response."""


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    """Normalizes to unit norm (a zero vector stays zero, with no division by zero)."""
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0 or not np.isfinite(norm):
        return vector
    return (vector / norm).astype(np.float32)


def _friendly_error(exc: Exception, base_url: str) -> str:
    if isinstance(exc, openai.AuthenticationError):
        return (
            f"Chave de embeddings recusada por {base_url}. "
            "Verifique EMBEDDING_API_KEY no arquivo .env."
        )
    if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
        return (
            f"Não foi possível conectar ao servidor de embeddings em {base_url}. "
            "Verifique EMBEDDING_BASE_URL e se o servidor está rodando."
        )
    if isinstance(exc, openai.NotFoundError):
        return (
            f"Modelo de embeddings não encontrado em {base_url}. "
            "Verifique EMBEDDING_MODEL."
        )
    if isinstance(exc, openai.RateLimitError):
        return f"Limite de requisições do provedor de embeddings atingido ({base_url})."
    return f"Falha no servidor de embeddings ({base_url}): {type(exc).__name__}."


def _dimensions_rejected(exc: Exception) -> bool:
    """Heuristic: does the 400 look like a rejection of the dimensions parameter?"""
    message = str(getattr(exc, "message", "") or exc).lower()
    return any(
        marker in message
        for marker in (
            "dimension",
            "unknown parameter",
            "unsupported",
            "not supported",
        )
    )


class EmbeddingClient:
    """Calls the /embeddings endpoint of any compatible provider."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        profile: EmbeddingProfile,
        dimensions: Optional[int] = None,
        batch_size: int = 32,
        timeout: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.profile = profile
        self.dimensions = dimensions
        self.batch_size = max(1, batch_size)
        self._send_dimensions = dimensions is not None
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
        )

    async def aclose(self) -> None:
        await self._client.close()

    # ------------------------------------------------------------------ #

    async def embed_documents(
        self,
        texts: Sequence[str],
        on_progress: Optional[Callable[[int, int], Awaitable[None]]] = None,
    ) -> list[np.ndarray]:
        """Embeds document chunks (applies format_document) in batches.

        on_progress(done, total) is awaited after each batch.
        """
        formatted = [self.profile.format_document(text) for text in texts]
        return await self._embed_all(formatted, on_progress)

    async def embed_query(self, text: str) -> np.ndarray:
        """Embeds the user's question (applies format_query)."""
        formatted = self.profile.format_query(text)
        vectors = await self._embed_all([formatted])
        return vectors[0]

    # ------------------------------------------------------------------ #

    async def _embed_all(
        self,
        texts: list[str],
        on_progress: Optional[Callable[[int, int], Awaitable[None]]] = None,
    ) -> list[np.ndarray]:
        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(await self._embed_batch(batch))
            if on_progress is not None:
                await on_progress(min(start + len(batch), len(texts)), len(texts))
        return vectors

    async def _embed_batch(self, batch: list[str]) -> list[np.ndarray]:
        attempts = [True, False] if self._send_dimensions else [False]
        last_exc: Exception | None = None
        for send_dimensions in attempts:
            try:
                response = await self._create(batch, send_dimensions)
            except openai.BadRequestError as exc:
                last_exc = exc
                if send_dimensions and _dimensions_rejected(exc):
                    log.warning(
                        "Servidor de embeddings recusou o parâmetro dimensions=%s; "
                        "continuando sem ele. Detalhe: %s",
                        self.dimensions,
                        str(exc)[:300],
                    )
                    self._send_dimensions = False
                    continue
                raise EmbeddingProviderError(_friendly_error(exc, self.base_url)) from exc
            except openai.OpenAIError as exc:
                raise EmbeddingProviderError(_friendly_error(exc, self.base_url)) from exc

            data = sorted(response.data, key=lambda item: item.index)
            if len(data) != len(batch):
                raise EmbeddingProviderError(
                    f"Provedor devolveu {len(data)} vetores para {len(batch)} textos."
                )
            return [np.asarray(item.embedding, dtype=np.float32) for item in data]
        raise EmbeddingProviderError(_friendly_error(last_exc, self.base_url))

    async def _create(self, batch: list[str], send_dimensions: bool):
        kwargs: dict = {"model": self.model, "input": batch}
        if send_dimensions and self.dimensions:
            kwargs["dimensions"] = self.dimensions
        return await self._client.embeddings.create(**kwargs)
