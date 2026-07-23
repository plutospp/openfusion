"""Tests for Anthropic OAuth transport (auth_type=anthropic_oauth).

Verifies the dispatch in UpstreamClient.chat_completion sends to the Anthropic
/v1/messages endpoint with correct headers/body, and normalizes the response to
OpenAI-compatible format.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from openfusion.config import AuthType, PanelMember
from openfusion.upstream import UpstreamClient


def _sse(obj: dict) -> str:
    """Build a single SSE data line from a dict."""
    return f"data: {json.dumps(obj)}\n\n"


def _member() -> PanelMember:
    return PanelMember(
        base_url="https://api.anthropic.com",
        api_key="anthropic-oauth-token",
        model="claude-sonnet-4-20250514",
        label="anthropic",
        auth_type=AuthType.ANTHROPIC_OAUTH,
    )


@pytest.mark.asyncio
async def test_anthropic_non_stream_dispatches_to_v1_messages(mock_router) -> None:
    """Non-streaming panel call hits /v1/messages and returns normalized OpenAI shape."""
    member = _member()
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_abc",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello from Claude"}],
                "model": member.model,
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    mock_router.post("https://api.anthropic.com/v1/messages").mock(side_effect=handler)

    client = UpstreamClient()
    try:
        result = await client.chat_completion(
            member,
            {"messages": [{"role": "user", "content": "hi"}]},
            stream=False,
            phase="panel",
        )
    finally:
        await client.aclose()

    # URL correct
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    # Headers
    headers = captured["headers"]
    assert headers["authorization"] == "Bearer anthropic-oauth-token"
    assert headers["anthropic-version"] == "2023-06-01"
    # Body is Anthropic Messages format
    body = captured["body"]
    assert body["model"] == member.model
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["stream"] is False
    # Response normalized to OpenAI shape
    assert isinstance(result, dict)
    assert result["choices"][0]["message"]["content"] == "Hello from Claude"
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["usage"]["prompt_tokens"] == 10
    assert result["usage"]["completion_tokens"] == 5
    assert result["usage"]["total_tokens"] == 15


@pytest.mark.asyncio
async def test_anthropic_extracts_system_from_openai_messages(mock_router) -> None:
    """System messages in OpenAI format are extracted to Anthropic's `system` field."""
    member = _member()
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "m",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "model": member.model,
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    mock_router.post("https://api.anthropic.com/v1/messages").mock(side_effect=handler)

    client = UpstreamClient()
    try:
        await client.chat_completion(
            member,
            {
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "hi"},
                ],
            },
            stream=False,
        )
    finally:
        await client.aclose()

    body = captured["body"]
    assert body["system"] == "You are helpful."
    assert body["messages"] == [{"role": "user", "content": "hi"}]


@pytest.mark.asyncio
async def test_anthropic_stream_normalizes_sse_chunks(mock_router) -> None:
    """Streaming dispatch normalizes Anthropic SSE events to OpenAI delta chunks."""
    member = _member()
    sse_lines = [
        _sse({"type": "message_start", "message": {"id": "m1", "model": "c", "usage": {"input_tokens": 8}}}),  # noqa: E501
        _sse({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}}),  # noqa: E501
        _sse({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " world"}}),  # noqa: E501
        _sse({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}}),  # noqa: E501
        "data: [DONE]\n\n",
    ]
    mock_router.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200, text="".join(sse_lines), headers={"content-type": "text/event-stream"}
        )
    )

    client = UpstreamClient()
    try:
        stream = await client.chat_completion(
            member,
            {"messages": [{"role": "user", "content": "hi"}]},
            stream=True,
            phase="judge",
        )
        chunks = []
        async for chunk in stream:
            chunks.append(chunk)
    finally:
        await client.aclose()

    # Extract text from normalized chunks
    text = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in chunks
        if "delta" in c.get("choices", [{}])[0]
    )
    assert text == "Hello world", f"got: {text}"
    # Last chunk has finish_reason
    last = chunks[-1]
    assert last["choices"][0]["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_anthropic_oauth_dispatch_includes_beta_headers(mock_router: respx.MockRouter) -> None:
    """Anthropic OAuth dispatch must send anthropic-beta with oauth-2025-04-20
    and a Claude-Code-shaped User-Agent."""
    route = mock_router.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5",
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        )
    )
    member = PanelMember(
        base_url="https://api.anthropic.com",
        api_key="sk-ant-oat-test-token",
        model="claude-sonnet-5",
        label="test-claude",
        auth_type="anthropic_oauth",
    )
    client = UpstreamClient()
    result = await client.chat_completion(
        member,
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
        stream=False,
    )
    assert isinstance(result, dict)
    assert result["choices"][0]["message"]["content"] == "hi"

    captured = route.calls.last.request
    assert "oauth-2025-04-20" in captured.headers["anthropic-beta"]
    assert "interleaved-thinking-2025-05-14" in captured.headers["anthropic-beta"]
    assert "context-management-2025-06-27" in captured.headers["anthropic-beta"]
    assert "claude-cli" in captured.headers["user-agent"]
    assert "x-client-request-id" in captured.headers
    await client.aclose()


@pytest.mark.asyncio
async def test_anthropic_dispatch_resolves_omp_provider(mock_router: respx.MockRouter) -> None:
    """A member with omp_provider set resolves its credential dynamically and
    uses the omp-resolved token (not the static api_key) in the Anthropic
    Authorization header — the same mechanism proven for the plain API-key
    dispatch path, now wired into _anthropic_dispatch too."""
    from unittest.mock import AsyncMock, patch

    from openfusion import auth as auth_mod

    route = mock_router.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_2",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5",
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        )
    )
    member = PanelMember(
        base_url="https://api.anthropic.com",
        api_key="static-fallback-should-not-be-used",
        model="claude-sonnet-5",
        label="l2-claude",
        auth_type="anthropic_oauth",
        omp_provider="anthropic",
    )
    auth_mod._OMP_CREDENTIAL_CACHE.pop("anthropic", None)
    try:
        with patch(
            "openfusion.auth._fetch_omp_token",
            new_callable=AsyncMock,
            return_value="sk-ant-oat-live-resolved-token",
        ) as mock_fetch:
            client = UpstreamClient()
            try:
                result = await client.chat_completion(
                    member,
                    {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
                    stream=False,
                )
            finally:
                await client.aclose()

        assert result["choices"][0]["message"]["content"] == "hi"
        mock_fetch.assert_called_once_with("anthropic")
        captured = route.calls.last.request
        assert captured.headers["authorization"] == "Bearer sk-ant-oat-live-resolved-token"
    finally:
        auth_mod._OMP_CREDENTIAL_CACHE.pop("anthropic", None)
