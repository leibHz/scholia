"""Chat client error contracts."""

import httpx
import openai
import pytest

from app.services.llm_client import LLMClient, ToolSupportError


def test_stream_tool_rejection_has_an_english_message(run):
    client = LLMClient("http://localhost/v1", "key", "chat-model")
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    response = httpx.Response(400, request=request)
    error = openai.BadRequestError(
        "does not support tools", response=response, body=None
    )

    async def failing_stream():
        raise error
        yield

    async def consume():
        async for _ in client._iterate(failing_stream(), tools_requested=True):
            pass

    with pytest.raises(ToolSupportError) as exc:
        run(consume())

    assert str(exc.value).startswith(
        "Provider rejected tools during streaming: does not support tools"
    )
