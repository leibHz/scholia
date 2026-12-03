"""Optional vision model (multimodal, OpenAI-compatible chat endpoint).

Used only when VISION_ENABLED=true. Two modes:
- "figures": describe charts, diagrams, tables and formulas; the page text is
  already extracted, so the model is told to skip it.
- "transcribe": the page has no usable text, so the model transcribes it.
"""

from __future__ import annotations

import base64
import logging
from typing import Literal

import openai
from openai import AsyncOpenAI

log = logging.getLogger("scholia.vision")

NO_FIGURES_MARKER = "SEM_FIGURAS"

PROMPT_FIGURES = (
    "Esta é uma página de material de estudo. Ignore o texto corrido, que já foi "
    "extraído. Descreva apenas figuras, gráficos, diagramas, tabelas e fórmulas que "
    "contenham informação. Para gráficos e tabelas, registre rótulos e valores. "
    "Responda em português do Brasil, em texto simples, sem comentários sobre a imagem. "
    f"Se não houver elementos visuais relevantes, responda exatamente: {NO_FIGURES_MARKER}"
)

PROMPT_TRANSCRIBE = (
    "Esta é uma página de material de estudo sem texto selecionável. Transcreva fielmente "
    "todo o texto da página, em português do Brasil, em texto simples, mantendo a ordem de "
    "leitura. Para figuras, gráficos e tabelas, acrescente entre colchetes uma descrição "
    "curta com os dados relevantes. Não acrescente comentários."
)


class VisionProviderError(Exception):
    """The vision endpoint failed or refused the request."""


class VisionClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 120.0,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self._client = AsyncOpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries
        )

    async def aclose(self) -> None:
        await self._client.close()

    async def describe(self, png: bytes, mode: Literal["figures", "transcribe"]) -> str:
        """Send one page image; return the text ('' when there is nothing to add)."""
        prompt = PROMPT_FIGURES if mode == "figures" else PROMPT_TRANSCRIBE
        data_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
            )
        except openai.OpenAIError as exc:
            raise VisionProviderError(_friendly_error(exc, self.base_url)) from exc

        text = ""
        if response.choices and response.choices[0].message.content:
            text = response.choices[0].message.content.strip()
        if mode == "figures" and text.strip(" .").upper() == NO_FIGURES_MARKER:
            return ""
        return text


def _friendly_error(exc: Exception, base_url: str) -> str:
    if isinstance(exc, openai.AuthenticationError):
        return f"chave do modelo de visão recusada por {base_url}"
    if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
        return f"sem conexão com o modelo de visão em {base_url}"
    if isinstance(exc, openai.NotFoundError):
        return "modelo de visão não encontrado (verifique VISION_MODEL)"
    if isinstance(exc, openai.RateLimitError):
        return "limite de requisições do modelo de visão atingido"
    if isinstance(exc, openai.BadRequestError):
        return "modelo recusou a imagem (ele aceita imagens de entrada?)"
    return f"erro no modelo de visão ({type(exc).__name__})"
