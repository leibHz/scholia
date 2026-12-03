"""
OpenAI-compatible chat client with streaming (AsyncOpenAI).

Converts the openai library's stream chunks into simple, uniform events
(StreamChunk): text content, tool call fragments, and finish_reason. The agent
therefore does not depend on the library's internal types, and it can be
tested with any object that offers the same interface.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional, Sequence

import openai
from openai import AsyncOpenAI

log = logging.getLogger("scholia.llm")


@dataclass
class ToolCallDelta:
    """Fragmento de tool call recebido num chunk de streaming."""

    index: int
    id: Optional[str] = None
    name: Optional[str] = None
    arguments: Optional[str] = None


@dataclass
class StreamChunk:
    """Evento unificado de streaming: texto, tool calls e/ou finish_reason."""

    content: Optional[str] = None
    tool_calls: Optional[list[ToolCallDelta]] = None
    finish_reason: Optional[str] = None


class LLMProviderError(Exception):
    """Chat provider unavailable, invalid key, unknown model..."""


class ToolSupportError(Exception):
    """The provider or model does not support tool calling (enables fallback mode)."""


def _friendly_error(exc: Exception, base_url: str) -> str:
    if isinstance(exc, openai.AuthenticationError):
        return (
            f"Chave de chat recusada por {base_url}. Verifique LLM_API_KEY no arquivo .env."
        )
    if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
        return (
            f"Não foi possível conectar ao servidor de chat em {base_url}. "
            "Verifique LLM_BASE_URL e se o servidor está rodando."
        )
    if isinstance(exc, openai.NotFoundError):
        return (
            f"Modelo de chat não encontrado em {base_url}. Verifique LLM_MODEL."
        )
    if isinstance(exc, openai.RateLimitError):
        return f"Limite de requisições do provedor de chat atingido ({base_url})."
    return f"Falha no servidor de chat ({base_url}): {type(exc).__name__}."


def _looks_like_tool_error(exc: Exception) -> bool:
    """Heuristic: does a 400 error mean tools are not supported?

    Exemplos reais: "does not support tools" (Ollama), "tools are not
    supported", "No endpoints found that support tool use" (OpenRouter).
    """
    message = str(getattr(exc, "message", "") or exc).lower()
    return "tool" in message or ("function" in message and "call" in message)


class ChatStream:
    """Stream de uma chamada de chat. Sempre chame aclose() ao terminar."""

    def __init__(self, iterator: AsyncIterator[StreamChunk], closer: Any) -> None:
        self._iterator = iterator
        self._closer = closer

    def __aiter__(self) -> AsyncIterator[StreamChunk]:
        return self._iterator

    async def aclose(self) -> None:
        try:
            result = self._closer()
            if result is not None and hasattr(result, "__await__"):
                await result
        except Exception:  # closing an already closed client must not raise
            log.debug("Falha ao fechar stream de chat", exc_info=True)


class LLMClient:
    """Chat com streaming para qualquer provedor OpenAI-compatible."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
        )

    async def aclose(self) -> None:
        await self._client.close()

    async def chat_stream(
        self,
        messages: Sequence[dict],
        tools: Optional[list[dict]] = None,
    ) -> ChatStream:
        """Opens the stream. Raises ToolSupportError if the model does not support tools."""
        kwargs: dict = {
            "model": self.model,
            "messages": list(messages),
            "stream": True,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        try:
            stream = await self._client.chat.completions.create(**kwargs)
        except openai.BadRequestError as exc:
            if tools and _looks_like_tool_error(exc):
                raise ToolSupportError(
                    f"provedor recusou tools: {str(exc)[:300]}"
                ) from exc
            raise LLMProviderError(_friendly_error(exc, self.base_url)) from exc
        except openai.OpenAIError as exc:
            raise LLMProviderError(_friendly_error(exc, self.base_url)) from exc

        return ChatStream(
            self._iterate(stream, tools_requested=bool(tools)),
            stream.close,
        )

    async def _iterate(
        self, stream: Any, tools_requested: bool
    ) -> AsyncIterator[StreamChunk]:
        try:
            async for raw in stream:
                choices = getattr(raw, "choices", None)
                if not choices:  # chunks de uso/keepalive de alguns provedores
                    continue
                choice = choices[0]
                delta = getattr(choice, "delta", None)
                content = getattr(delta, "content", None) if delta else None
                tool_calls: Optional[list[ToolCallDelta]] = None
                raw_tool_calls = getattr(delta, "tool_calls", None) if delta else None
                if raw_tool_calls:
                    tool_calls = []
                    for fragment in raw_tool_calls:
                        function = getattr(fragment, "function", None)
                        tool_calls.append(
                            ToolCallDelta(
                                index=(
                                    fragment.index
                                    if fragment.index is not None
                                    else 0
                                ),
                                id=fragment.id,
                                name=getattr(function, "name", None) if function else None,
                                arguments=(
                                    getattr(function, "arguments", None)
                                    if function
                                    else None
                                ),
                            )
                        )
                finish_reason = getattr(choice, "finish_reason", None)
                if content or tool_calls or finish_reason:
                    yield StreamChunk(
                        content=content,
                        tool_calls=tool_calls,
                        finish_reason=finish_reason,
                    )
        except openai.BadRequestError as exc:
            if tools_requested and _looks_like_tool_error(exc):
                raise ToolSupportError(
                    f"provedor recusou tools durante o stream: {str(exc)[:300]}"
                ) from exc
            raise LLMProviderError(_friendly_error(exc, self.base_url)) from exc
        except openai.OpenAIError as exc:
            raise LLMProviderError(_friendly_error(exc, self.base_url)) from exc
