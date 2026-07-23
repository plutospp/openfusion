"""Tests for the OpenAI Responses API transport (auth_type=openai_responses).

Covers the Sakana/fugu-ultra dispatch path: request shape sent to /v1/responses,
non-streaming response normalization, streaming chunk normalization, and that
a plain Bearer header is used (no Codex-specific headers).
"""

from __future__ import annotations

import json

import pytest
import respx

from openfusion.auth import build_responses_api_headers, normalize_codex_response, normalize_codex_stream_chunk
from openfusion.config import AuthType, PanelMember
from openfusion.upstream import UpstreamClient


# ---------------------------------------------------------------------------
# Unit tests -- build_responses_api_headers
# ---------------------------------------------------------------------------


def test_responses_api_headers_plain_bearer() -> None:
    headers = build_responses_api_headers("sk-test-123")
    assert headers["Authorization"] == "Bearer sk-test-123"
    assert headers["Content-Type"] == "application/json"
    assert headers["Accept"] == "text/event-stream"
    # Must NOT contain Codex-specific or Anthropic-specific headers.
    assert "anthropic-beta" not in headers
    assert "anthropic-version" not in headers
    assert "x-client-request-id" not in headers


# ---------------------------------------------------------------------------
# Unit tests -- normalize_codex_stream_chunk reuse for Responses API
# ---------------------------------------------------------------------------


def test_responses_api_stream_chunk_text_delta() -> None:
    """response.output_text.delta -> OpenAI delta chunk."""
    chunk = {"type": "response.output_text.delta", "delta": "Hello"}
    result = normalize_codex_stream_chunk(chunk, "fugu-ultra")
    assert result is not None
    assert result["choices"][0]["delta"]["content"] == "Hello"
    assert result["model"] == "fugu-ultra"


def test_responses_api_stream_chunk_completed() -> None:
    """response.completed -> finish_reason stop."""
    chunk = {"type": "response.completed", "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}}
    result = normalize_codex_stream_chunk(chunk, "fugu-ultra")
    assert result is not None
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["usage"]["prompt_tokens"] == 5


def test_responses_api_stream_chunk_skip() -> None:
    """Events with no text/finish/usage return None."""
    chunk = {"type": "response.created"}
    assert normalize_codex_stream_chunk(chunk, "fugu-ultra") is None


# ---------------------------------------------------------------------------
# Unit tests -- normalize_codex_response reuse for Responses API
# ---------------------------------------------------------------------------


def test_responses_api_non_streaming_merge() -> None:
    """Multiple text-delta + completed chunks -> one merged response."""
    chunks = [
        {"type": "response.output_text.delta", "delta": "Hel"},
        {"type": "response.output_text.delta", "delta": "lo"},
        {"type": "response.completed", "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}},
    ]
    result = normalize_codex_response(chunks, "fugu-ultra")
    assert result["choices"][0]["message"]["content"] == "Hello"
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["model"] == "fugu-ultra"
    assert result["usage"]["total_tokens"] == 7


# ---------------------------------------------------------------------------
# Dispatch tests -- UpstreamClient + respx
# ---------------------------------------------------------------------------


_SAKANA_MEMBER = PanelMember(
    base_url="https://api.sakana.ai/v1",
    api_key="sk-sakana-test",
    model="fugu-ultra",
    label="l2-fugu-ultra",
    auth_type=AuthType.OPENAI_RESPONSES,
    max_input_tokens=1000000,
)


def _sse_lines(events: list[dict]) -> str:
    """Build an SSE body from a list of event dicts."""
    return "\n".join(f"data: {json.dumps(e)}" for e in events) + "\ndata: [DONE]\n"


@pytest.mark.asyncio
async def test_responses_api_non_stream_dispatches(mock_router: respx.MockRouter) -> None:
    """Non-streaming call POSTs /responses and returns OpenAI-format merged response."""
    sse_body = _sse_lines([
        {"type": "response.output_text.delta", "delta": "OK"},
        {"type": "response.completed", "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}},
    ])
    route = mock_router.post("https://api.sakana.ai/v1/responses").mock(
        return_value=respx.MockResponse(
            status_code=200,
            text=sse_body,
            headers={"content-type": "text/event-stream"},
        )
    )
    client = UpstreamClient()
    result = await client.chat_completion(
        _SAKANA_MEMBER,
        {"messages": [{"role": "user", "content": "test"}], "max_tokens": 100},
        stream=False,
    )
    assert isinstance(result, dict)
    assert result["choices"][0]["message"]["content"] == "OK"
    assert result["model"] == "fugu-ultra"

    captured = route.calls.last.request
    body = json.loads(captured.content)
    assert body["model"] == "fugu-ultra"
    assert body["input"] == [{"role": "user", "content": "test"}]
    assert body["max_output_tokens"] == 100
    assert body["stream"] is True  # Always streams upstream
    assert captured.headers["authorization"] == "Bearer sk-sakana-test"
    # No Codex-specific headers
    assert "anthropic-beta" not in captured.headers
    await client.aclose()


@pytest.mark.asyncio
async def test_responses_api_stream_dispatches(mock_router: respx.MockRouter) -> None:
    """Streaming call yields OpenAI-format chunks from Responses API SSE events."""
    sse_body = _sse_lines([
        {"type": "response.output_text.delta", "delta": "Hello"},
        {"type": "response.output_text.delta", "delta": " world"},
        {"type": "response.completed", "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}},
    ])
    mock_router.post("https://api.sakana.ai/v1/responses").mock(
        return_value=respx.MockResponse(
            status_code=200,
            text=sse_body,
            headers={"content-type": "text/event-stream"},
        )
    )
    client = UpstreamClient()
    chunks: list[dict] = []
    stream_result = await client.chat_completion(
        _SAKANA_MEMBER,
        {"messages": [{"role": "user", "content": "test"}]},
        stream=True,
    )
    assert not isinstance(stream_result, dict)
    async for chunk in stream_result:
        chunks.append(chunk)

    assert any(
        c.get("choices", [{}])[0].get("delta", {}).get("content") == "Hello" for c in chunks
    )
    assert any(
        c.get("choices", [{}])[0].get("delta", {}).get("content") == " world" for c in chunks
    )
    await client.aclose()
