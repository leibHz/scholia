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

NO_FIGURES_MARKER = "NO_FIGURES"

PROMPT_FIGURES = (
    "This is a page from study material. Ignore the running text because it has already "
    "been extracted. Describe only figures, charts, diagrams, tables, and formulas that "
    "contain information. For charts and tables, record labels and values. Respond in "
    "English, in plain text, without commenting on the image itself. If there are no "
    f"relevant visual elements, respond exactly: {NO_FIGURES_MARKER}"
)

PROMPT_TRANSCRIBE = (
    "This is a page from study material without selectable text. Faithfully transcribe "
    "all text on the page in its original language, using plain text and preserving the "
    "reading order. Do not translate the source text. For figures, charts, and tables, "
    "add a short English description in brackets with the relevant data. Do not add comments."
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
        return f"Vision model API key rejected by {base_url}"
    if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
        return f"Could not connect to the vision model at {base_url}"
    if isinstance(exc, openai.NotFoundError):
        return "Vision model not found (check VISION_MODEL)"
    if isinstance(exc, openai.RateLimitError):
        return "Vision model request rate limit reached"
    if isinstance(exc, openai.BadRequestError):
        return "The model rejected the image (does it accept image input?)"
    return f"Vision model error ({type(exc).__name__})"
