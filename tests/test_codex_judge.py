"""Codex judge transport tests."""

from __future__ import annotations

import pytest
from openfusion.codex import (
    codex_headers,
    codex_responses_url,
    get_codex_account_id,
    strip_codex_output_caps,
)
from openfusion.config import JudgeConfig, JudgeTransport, PanelMember, AuthType
from openfusion.upstream import UpstreamClient
import json
import httpx

_CODEX_PAYLOAD = {
    "https://api.openai.com/auth": {
        "chatgpt_account_id": "test-account-123"
    }
}
_CODEX_TOKEN = f"eyJhbGciOiJIUzI1NiJ9.{__import__('base64').urlsafe_b64encode(__import__('json').dumps(_CODEX_PAYLOAD).encode()).decode().rstrip('=')}.fake"



def test_codex_account_id_extracts_claim() -> None:
    payload = {
        "https://api.openai.com/auth": {
            "chatgpt_account_id": "test-account-123"
        }
    }
    encoded = __import__("base64").urlsafe_b64encode(__import__("json").dumps(payload).encode()).decode().rstrip("=")
    token = f"eyJhbGciOiJIUzI1NiJ9.{encoded}.fake"
    assert get_codex_account_id(token) == "test-account-123"



def test_codex_account_id_rejects_bad_token() -> None:
    with pytest.raises(ValueError):
        get_codex_account_id("not-a-jwt")


def test_codex_url_normalization() -> None:
    base = "https://chatgpt.com/backend-api"
    assert codex_responses_url(base) == "https://chatgpt.com/backend-api/codex/responses"
    assert codex_responses_url(base + "/codex") == "https://chatgpt.com/backend-api/codex/responses"
    assert codex_responses_url(base + "/codex/responses") == "https://chatgpt.com/backend-api/codex/responses"


def test_codex_headers_include_required_fields() -> None:
    headers = codex_headers("token", "account-1", session_id="s1")
    assert headers["Authorization"] == "Bearer token"
    assert headers["chatgpt-account-id"] == "account-1"
    assert headers["OpenAI-Beta"] == "responses=experimental"
    assert headers["originator"] == "pi"
    assert headers["accept"] == "text/event-stream"
    assert headers["session_id"] == "s1"
    assert headers["conversation_id"] == "s1"
    assert headers["x-client-request-id"] == "s1"


def test_strip_codex_output_caps_removes_rejected_keys() -> None:
    body = {
        "max_tokens": 10,
        "max_completion_tokens": 20,
        "max_output_tokens": 30,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 40,
        "min_p": 0.1,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "frequency_penalty": 0.0,
        "stop": ["END"],
        "model": "gpt-5.5",
        "input": "hello",
    }
    cleaned = strip_codex_output_caps(body)
    assert cleaned == {"model": "gpt-5.5", "input": "hello"}
    assert "max_tokens" not in cleaned
    assert "temperature" not in cleaned


def test_judge_config_accepts_codex_transport_alias() -> None:
    cfg = JudgeConfig(
        base_url="https://chatgpt.com/backend-api",
        api_key="token",
        model="gpt-5.5",
        transport="openai-codex-responses",
    )
    assert cfg.transport == JudgeTransport.OPENAI_CODEX_RESPONSES


def test_judge_config_defaults_to_chat_completions() -> None:
    cfg = JudgeConfig(
        base_url="https://example.com/v1",
        api_key="k",
        model="j",
    )
    assert cfg.transport == JudgeTransport.CHAT_COMPLETIONS


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj)}\n\n"


@pytest.mark.asyncio
async def test_codex_panel_non_stream_dispatches_correctly(mock_router) -> None:
    member = PanelMember(
        base_url="https://chatgpt.com/backend-api",
        api_key=_CODEX_TOKEN,
        model="gpt-5.5",
        label="codex-member",
        auth_type=AuthType.OPENAI_CODEX_OAUTH,
    )
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            text=_sse({"type": "response.output_text.delta", "delta": "Hello from Codex", "finish_reason": "stop"})
            + _sse({"type": "response.completed", "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})
            + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    mock_router.post(
        "https://chatgpt.com/backend-api/codex/responses"
    ).mock(side_effect=handler)

    client = UpstreamClient()
    try:
        result = await client.chat_completion(
            member,
            {
                "messages": [
                    {"role": "system", "content": "You are a coder"},
                    {"role": "user", "content": "write code"},
                ],
                "temperature": 0.5,
            },
            stream=False,
        )
    finally:
        await client.aclose()

    assert "codex/responses" in captured["url"]
    assert captured["headers"]["authorization"] == f"Bearer {_CODEX_TOKEN}"
    assert captured["headers"]["chatgpt-account-id"] == "test-account-123"
    
    body = captured["body"]
    assert body["instructions"] == "You are a coder"
    assert body["input"] == [{"role": "user", "content": "write code"}]
    assert "temperature" not in body  # stripped
    
    assert result["choices"][0]["message"]["content"] == "Hello from Codex"
    assert result["usage"]["total_tokens"] == 15


@pytest.mark.asyncio
async def test_codex_panel_stream_yields_deltas(mock_router) -> None:
    member = PanelMember(
        base_url="https://chatgpt.com/backend-api",
        api_key=_CODEX_TOKEN,
        model="gpt-5.5",
        label="codex-member",
        auth_type=AuthType.OPENAI_CODEX_OAUTH,
    )

    mock_router.post(
        "https://chatgpt.com/backend-api/codex/responses"
    ).mock(return_value=httpx.Response(
        200,
        text=_sse({"type": "response.output_text.delta", "delta": "Hi"})
        + _sse({"type": "response.completed", "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}})
        + "data: [DONE]\n\n",
        headers={"content-type": "text/event-stream"},
    ))

    client = UpstreamClient()
    try:
        stream = await client.chat_completion(
            member,
            {"messages": [{"role": "user", "content": "hi"}]},
            stream=True,
        )
        chunks = [chunk async for chunk in stream]
    finally:
        await client.aclose()

    assert len(chunks) == 2
    assert chunks[0]["choices"][0]["delta"]["content"] == "Hi"
    assert chunks[1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[1]["usage"]["total_tokens"] == 6

