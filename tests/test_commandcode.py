"""Tests for the CommandCode transport (auth_type=command_code).

Covers:
  - Pure converters: openai_messages_to_commandcode, openai_tools_to_commandcode,
    parse_commandcode_stream_line.
  - CommandCodeStreamNormalizer: text path, tool path, error path.
  - normalize_commandcode_response: text + tool aggregation, and error surfacing.
  - End-to-end dispatch via UpstreamClient with respx-mocked /alpha/generate
    (non-streaming aggregation + streaming).
"""

from __future__ import annotations

import json

import httpx
import pytest

from openfusion.commandcode import (
    CommandCodeStreamNormalizer,
    build_commandcode_headers,
    build_commandcode_request,
    normalize_commandcode_response,
    openai_messages_to_commandcode,
    openai_tools_to_commandcode,
    parse_commandcode_stream_line,
)
from openfusion.config import (
    AuthType,
    OpenFusionConfig,
    PanelMember,
    PassThroughConfig,
    Strategy,
)
from openfusion.errors import UpstreamError
from openfusion.server import create_app
from openfusion.upstream import UpstreamClient

# ---------------------------------------------------------------------------
# Unit tests — converters
# ---------------------------------------------------------------------------


def test_openai_messages_to_commandcode_user_passthrough() -> None:
    """Plain user text passes through as {role:user, content}."""
    out = openai_messages_to_commandcode(
        [{"role": "user", "content": "hello"}]
    )
    assert out == [{"role": "user", "content": "hello"}]


def test_openai_messages_to_commandcode_user_list_content() -> None:
    """List-of-text-parts user content passes through unchanged."""
    content = [{"type": "text", "text": "hi"}]
    out = openai_messages_to_commandcode([{"role": "user", "content": content}])
    assert out == [{"role": "user", "content": content}]


def test_openai_messages_to_commandcode_assistant_with_tool_calls() -> None:
    """Assistant content + tool_calls: arguments JSON string becomes a parsed dict."""
    out = openai_messages_to_commandcode(
        [
            {
                "role": "assistant",
                "content": "thinking...",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": '{"path": "/x"}',
                        },
                    }
                ],
            }
        ]
    )
    assert len(out) == 1
    msg = out[0]
    assert msg["role"] == "assistant"
    parts = msg["content"]
    # text part from string content
    assert {"type": "text", "text": "thinking..."} in parts
    # tool-call part with parsed arguments (JSON string -> dict)
    tc = next(p for p in parts if p.get("type") == "tool-call")
    assert tc["toolCallId"] == "call_1"
    assert tc["toolName"] == "read"
    assert tc["input"] == {"path": "/x"}


def test_openai_messages_to_commandcode_assistant_bad_arguments() -> None:
    """Malformed arguments JSON falls back to {}."""
    out = openai_messages_to_commandcode(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c",
                        "function": {"name": "f", "arguments": "not-json"},
                    }
                ],
            }
        ]
    )
    tc = out[0]["content"][0]
    assert tc["input"] == {}


def test_openai_messages_to_commandcode_tool_role() -> None:
    """OpenAI tool message → CC {role:tool, content:[{type:tool-result,...}]}."""
    out = openai_messages_to_commandcode(
        [{"role": "tool", "tool_call_id": "tc_9", "content": "42"}]
    )
    assert out == [
        {
            "role": "tool",
            "content": [
                {
                    "type": "tool-result",
                    "toolCallId": "tc_9",
                    "toolName": "",
                    "output": {"type": "text", "value": "42"},
                }
            ],
        }
    ]


def test_openai_messages_to_commandcode_empty() -> None:
    """Empty messages list → []."""
    assert openai_messages_to_commandcode([]) == []
    assert openai_messages_to_commandcode(None) == []


def test_openai_messages_to_commandcode_skips_malformed_tool_call() -> None:
    """A tool_calls entry missing `function` is skipped, others are kept."""
    out = openai_messages_to_commandcode(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    "not-a-dict",
                    {"id": "c", "function": {"name": "f", "arguments": "{}"}},
                    {"id": "c2"},  # missing function
                ],
            }
        ]
    )
    parts = out[0]["content"]
    assert len(parts) == 1  # only the valid one
    assert parts[0]["type"] == "tool-call"


def test_openai_tools_to_commandcode() -> None:
    """OpenAI tool schema → CC tool schema."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "read a file",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    out = openai_tools_to_commandcode(tools)
    assert out == [
        {
            "type": "function",
            "name": "read",
            "description": "read a file",
            "input_schema": {"type": "object", "properties": {}},
        }
    ]


def test_openai_tools_to_commandcode_empty() -> None:
    """None / [] tools → []."""
    assert openai_tools_to_commandcode(None) == []
    assert openai_tools_to_commandcode([]) == []


def test_openai_tools_to_commandcode_skips_non_function() -> None:
    """Non-function tool types are skipped."""
    out = openai_tools_to_commandcode(
        [
            {"type": "code_interpreter"},
            {"type": "function", "function": {"name": "f"}},
        ]
    )
    assert len(out) == 1
    assert out[0]["name"] == "f"


def test_parse_commandcode_stream_line_variants() -> None:
    """Bare JSON and data:-prefixed lines parse; others return None."""
    assert parse_commandcode_stream_line('{"type":"text-delta","text":"a"}') == {
        "type": "text-delta",
        "text": "a",
    }
    assert parse_commandcode_stream_line(
        'data: {"type":"text-delta","text":"b"}'
    ) == {"type": "text-delta", "text": "b"}
    # data: prefix with spaces
    assert parse_commandcode_stream_line(
        'data:{"type":"text-delta","text":"c"}'
    ) == {"type": "text-delta", "text": "c"}
    # skipped lines
    assert parse_commandcode_stream_line("") is None
    assert parse_commandcode_stream_line("   ") is None
    assert parse_commandcode_stream_line(":comment") is None
    assert parse_commandcode_stream_line("event: foo") is None
    assert parse_commandcode_stream_line("data: [DONE]") is None
    assert parse_commandcode_stream_line("[DONE]") is None
    # invalid JSON → None (no raise)
    assert parse_commandcode_stream_line("not json") is None
    assert parse_commandcode_stream_line('data: {bad') is None
    # None input → None
    assert parse_commandcode_stream_line(None) is None


# ---------------------------------------------------------------------------
# Unit tests — build_commandcode_request / headers
# ---------------------------------------------------------------------------


def test_build_commandcode_headers() -> None:
    headers = build_commandcode_headers("user_abc")
    assert headers["Authorization"] == "Bearer user_abc"
    assert headers["Content-Type"] == "application/json"
    assert headers["x-command-code-version"] == "0.29.0"
    assert headers["x-cli-environment"] == "production"
    assert headers["x-co-flag"] == "false"


def test_build_commandcode_request_envelope_shape() -> None:
    payload = build_commandcode_request(
        model="deepseek/deepseek-v4-flash",
        messages=[{"role": "user", "content": "hi"}],
        system="be brief",
        tools=None,
        max_tokens=80,
        temperature=0.5,
    )
    # envelope keys
    assert set(payload.keys()) == {"config", "memory", "taste", "skills", "params", "threadId"}
    assert payload["memory"] is None
    # threadId must be a canonical hyphenated UUID (real CC API rejects "")
    import re
    assert re.fullmatch(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        payload["threadId"],
    )
    # params shape
    params = payload["params"]
    assert params["model"] == "deepseek/deepseek-v4-flash"
    assert params["system"] == "be brief"
    assert params["max_tokens"] == 80
    assert params["temperature"] == 0.5
    assert params["stream"] is True
    # messages converted
    assert params["messages"] == [{"role": "user", "content": "hi"}]


def test_build_commandcode_request_defaults() -> None:
    """max_tokens and temperature fall back to CC defaults when not provided."""
    payload = build_commandcode_request(
        model="m", messages=[], system=None, tools=None,
        max_tokens=None, temperature=None,
    )
    assert payload["params"]["max_tokens"] == 64_000
    assert payload["params"]["temperature"] == 0.3
    assert payload["params"]["system"] == ""


# ---------------------------------------------------------------------------
# Unit tests — CommandCodeStreamNormalizer
# ---------------------------------------------------------------------------


def test_normalizer_text_path() -> None:
    """text-delta events emit content deltas; finish emits terminal chunk + usage."""
    norm = CommandCodeStreamNormalizer()
    c1 = norm({"type": "text-delta", "text": "He"}, "m")
    c2 = norm({"type": "text-delta", "text": "llo"}, "m")
    c3 = norm(
        {
            "type": "finish",
            "finishReason": "stop",
            "totalUsage": {"inputTokens": 5, "outputTokens": 2},
        },
        "m",
    )
    assert c1 == {
        "choices": [{"index": 0, "delta": {"content": "He"}, "finish_reason": None}],
        "model": "m",
    }
    assert c2["choices"][0]["delta"]["content"] == "llo"
    # terminal chunk
    assert c3["choices"][0]["delta"] == {}
    assert c3["choices"][0]["finish_reason"] == "stop"
    assert c3["usage"] == {
        "prompt_tokens": 5,
        "completion_tokens": 2,
        "total_tokens": 7,
    }


def test_normalizer_reasoning_dropped() -> None:
    """reasoning-* events return None (dropped in pass-through)."""
    norm = CommandCodeStreamNormalizer()
    assert norm({"type": "reasoning-start"}, "m") is None
    assert norm({"type": "reasoning-delta", "text": "hm"}, "m") is None
    assert norm({"type": "reasoning-end"}, "m") is None


def test_normalizer_tool_path() -> None:
    """tool-call events emit indexed tool_calls deltas; finish forces tool_calls reason."""
    norm = CommandCodeStreamNormalizer()
    c1 = norm(
        {
            "type": "tool-call",
            "toolCallId": "c1",
            "toolName": "read",
            "input": {"p": "/x"},
        },
        "m",
    )
    c2 = norm({"type": "finish", "finishReason": "stop"}, "m")

    # first tool delta: index 0, arguments as JSON string
    tc = c1["choices"][0]["delta"]["tool_calls"][0]
    assert tc["index"] == 0
    assert tc["id"] == "c1"
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "read"
    assert json.loads(tc["function"]["arguments"]) == {"p": "/x"}

    # second tool-call → index 1
    c3 = norm(
        {"type": "tool-call", "toolCallId": "c2", "toolName": "write", "args": {"q": 1}},
        "m",
    )
    assert c3["choices"][0]["delta"]["tool_calls"][0]["index"] == 1

    # finish forced to tool_calls because tools were emitted
    assert c2["choices"][0]["finish_reason"] == "tool_calls"


def test_normalizer_finish_length_reason() -> None:
    """max_tokens finish reason maps to 'length'."""
    norm = CommandCodeStreamNormalizer()
    c = norm({"type": "finish", "finishReason": "max_tokens"}, "m")
    assert c["choices"][0]["finish_reason"] == "length"


def test_normalizer_tool_call_arguments_fallbacks() -> None:
    """args/arguments fields also accepted when input missing."""
    norm = CommandCodeStreamNormalizer()
    c = norm(
        {"type": "tool-call", "toolCallId": "c", "toolName": "f", "arguments": {"a": 1}},
        "m",
    )
    args = c["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(args) == {"a": 1}


def test_normalizer_error_raises() -> None:
    """error event raises UpstreamError, does not return None."""
    norm = CommandCodeStreamNormalizer()
    with pytest.raises(UpstreamError, match="boom"):
        norm({"type": "error", "error": {"message": "boom"}}, "m")
    # string error field
    with pytest.raises(UpstreamError, match="str err"):
        norm({"type": "error", "error": "str err"}, "m")
    # missing message → generic
    with pytest.raises(UpstreamError, match="Command Code stream error"):
        norm({"type": "error"}, "m")


def test_normalizer_unknown_event_returns_none() -> None:
    norm = CommandCodeStreamNormalizer()
    assert norm({"type": "something-else"}, "m") is None
    assert norm({"type": ""}, "m") is None
    assert norm({}, "m") is None


def test_normalizer_empty_text_delta_returns_none() -> None:
    """A text-delta with empty text yields nothing."""
    norm = CommandCodeStreamNormalizer()
    assert norm({"type": "text-delta", "text": ""}, "m") is None


# ---------------------------------------------------------------------------
# Unit tests — normalize_commandcode_response (non-streaming aggregator)
# ---------------------------------------------------------------------------


def test_normalize_response_text_path() -> None:
    chunks = [
        {"type": "text-delta", "text": "Hel"},
        {"type": "text-delta", "text": "lo"},
        {
            "type": "finish",
            "finishReason": "stop",
            "totalUsage": {"inputTokens": 5, "outputTokens": 2},
        },
    ]
    result = normalize_commandcode_response(chunks, "m")
    assert result["object"] == "chat.completion"
    assert result["model"] == "m"
    assert result["choices"][0]["message"] == {"role": "assistant", "content": "Hello"}
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["usage"] == {
        "prompt_tokens": 5,
        "completion_tokens": 2,
        "total_tokens": 7,
    }


def test_normalize_response_tool_path() -> None:
    chunks = [
        {
            "type": "tool-call",
            "toolCallId": "c1",
            "toolName": "read",
            "input": {"p": "/x"},
        },
        {"type": "finish", "finishReason": "stop"},
    ]
    result = normalize_commandcode_response(chunks, "m")
    msg = result["choices"][0]["message"]
    assert msg["role"] == "assistant"
    assert msg["content"] == ""
    assert "tool_calls" in msg
    tc = msg["tool_calls"][0]
    assert tc["id"] == "c1"
    assert tc["function"]["name"] == "read"
    assert json.loads(tc["function"]["arguments"]) == {"p": "/x"}
    assert result["choices"][0]["finish_reason"] == "tool_calls"
    # no usage in finish event → no usage key
    assert "usage" not in result


def test_normalize_response_empty_chunks() -> None:
    """No events → empty content, stop reason, no usage."""
    result = normalize_commandcode_response([], "m")
    assert result["choices"][0]["message"] == {"role": "assistant", "content": ""}
    assert result["choices"][0]["finish_reason"] == "stop"
    assert "usage" not in result


def test_normalize_response_error_surfaces() -> None:
    """An error event mid-aggregation must raise, not produce an empty completion."""
    chunks = [
        {"type": "text-delta", "text": "partial"},
        {"type": "error", "error": {"message": "boom"}},
    ]
    with pytest.raises(UpstreamError, match="boom"):
        normalize_commandcode_response(chunks, "m")


# ---------------------------------------------------------------------------
# End-to-end dispatch tests (UpstreamClient + respx)
# ---------------------------------------------------------------------------


_CC_MEMBER = PanelMember(
    base_url="https://mock.commandcode",
    api_key="user_test_key",
    model="deepseek/deepseek-v4-flash",
    label="cc-test",
    auth_type=AuthType.COMMAND_CODE,
)


def _cc_lines(events: list[dict]) -> str:
    """Build a newline-delimited CC event stream body."""
    return "\n".join(json.dumps(e) for e in events) + "\n"


@pytest.mark.asyncio
async def test_commandcode_non_stream_dispatches_to_alpha_generate(mock_router) -> None:
    """Non-streaming call POSTs /alpha/generate with the CC envelope and returns OpenAI shape."""
    member = _CC_MEMBER
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            text=_cc_lines(
                [
                    {"type": "text-delta", "text": "Hello"},
                    {
                        "type": "finish",
                        "finishReason": "stop",
                        "totalUsage": {"inputTokens": 4, "outputTokens": 1},
                    },
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    mock_router.post("https://mock.commandcode/alpha/generate").mock(side_effect=handler)

    client = UpstreamClient()
    try:
        result = await client.chat_completion(
            member,
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 80},
            stream=False,
            phase="pass-through",
        )
    finally:
        await client.aclose()

    # URL
    assert captured["url"] == "https://mock.commandcode/alpha/generate"
    # Headers
    headers = captured["headers"]
    assert headers["authorization"] == "Bearer user_test_key"
    assert headers["x-command-code-version"] == "0.29.0"
    # Body is the CC envelope
    body = captured["body"]
    assert body["params"]["model"] == member.model
    assert body["params"]["messages"] == [{"role": "user", "content": "hi"}]
    assert body["params"]["max_tokens"] == 80
    assert body["params"]["stream"] is True
    # Response normalized to OpenAI shape
    assert isinstance(result, dict)
    assert result["choices"][0]["message"]["content"] == "Hello"
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["usage"]["total_tokens"] == 5


@pytest.mark.asyncio
async def test_commandcode_stream_normalizes_to_openai_sse(mock_router) -> None:
    """Streaming call yields OpenAI-format chunks from CC events."""
    member = _CC_MEMBER
    mock_router.post("https://mock.commandcode/alpha/generate").mock(
        return_value=httpx.Response(
            200,
            text=_cc_lines(
                [
                    {"type": "text-delta", "text": "He"},
                    {"type": "text-delta", "text": "llo"},
                    {
                        "type": "finish",
                        "finishReason": "stop",
                        "totalUsage": {"inputTokens": 3, "outputTokens": 2},
                    },
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )
    )

    client = UpstreamClient()
    try:
        stream = await client.chat_completion(
            member,
            {"messages": [{"role": "user", "content": "hi"}]},
            stream=True,
            phase="pass-through",
        )
        chunks = [c async for c in stream]
    finally:
        await client.aclose()

    # text assembled from content deltas
    text = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in chunks
        if c.get("choices")
        and "delta" in c["choices"][0]
        and c["choices"][0]["delta"].get("content")
    )
    assert text == "Hello"
    # terminal chunk carries finish_reason + usage
    last = chunks[-1]
    assert last["choices"][0]["finish_reason"] == "stop"
    assert last["usage"]["total_tokens"] == 5


@pytest.mark.asyncio
async def test_commandcode_stream_error_surfaces(mock_router) -> None:
    """A CC error event in the stream raises UpstreamError through the dispatch."""
    member = _CC_MEMBER
    mock_router.post("https://mock.commandcode/alpha/generate").mock(
        return_value=httpx.Response(
            200,
            text=_cc_lines([{"type": "error", "error": {"message": "rate limited"}}]),
            headers={"content-type": "text/event-stream"},
        )
    )
    client = UpstreamClient()
    try:
        with pytest.raises(UpstreamError, match="rate limited"):
            await client.chat_completion(
                member,
                {"messages": [{"role": "user", "content": "hi"}]},
                stream=False,
                phase="pass-through",
            )
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_commandcode_http_error_surfaces(mock_router) -> None:
    """A >=400 HTTP response raises UpstreamError (not swallowed)."""
    member = _CC_MEMBER
    mock_router.post("https://mock.commandcode/alpha/generate").mock(
        return_value=httpx.Response(500, text="internal error")
    )
    client = UpstreamClient()
    try:
        with pytest.raises(UpstreamError):
            await client.chat_completion(
                member,
                {"messages": [{"role": "user", "content": "hi"}]},
                stream=False,
                phase="pass-through",
            )
    finally:
        await client.aclose()


# ---------------------------------------------------------------------------
# End-to-end via the FastAPI server (pass-through path)
# ---------------------------------------------------------------------------


def _cc_config() -> OpenFusionConfig:
    """Config with a CC member in extra_pass_through pointing at a mock URL."""
    return OpenFusionConfig(
        strategy=Strategy.SELF_FUSION,
        panel=[
            PanelMember(
                base_url="https://mock.upstream/v1",
                api_key="panel-key",
                model="test-model",
                label="panel-a",
            )
        ],
        pass_through=PassThroughConfig(
            base_url="https://mock.upstream/v1",
            api_key="pass-key",
            model="pass-model",
        ),
        extra_pass_through=[_CC_MEMBER],
    )


@pytest.mark.asyncio
async def test_commandcode_server_pass_through_non_stream(
    mock_router, tmp_path
) -> None:
    """POST /v1/chat/completions with a CC model routes through /alpha/generate."""
    app = create_app(_cc_config())
    transport = httpx.ASGITransport(app=app)
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            text=_cc_lines(
                [
                    {"type": "text-delta", "text": "hi back"},
                    {"type": "finish", "finishReason": "stop"},
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    mock_router.post("https://mock.commandcode/alpha/generate").mock(side_effect=handler)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-v4-flash",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["choices"][0]["message"]["content"] == "hi back"
    assert data["choices"][0]["finish_reason"] == "stop"
    # the CC envelope was sent
    assert captured["url"] == "https://mock.commandcode/alpha/generate"
    assert captured["body"]["params"]["model"] == "deepseek/deepseek-v4-flash"


@pytest.mark.asyncio
async def test_commandcode_server_pass_through_stream(
    mock_router,
) -> None:
    """Streaming POST /v1/chat/completions returns OpenAI-format SSE with [DONE]."""
    app = create_app(_cc_config())
    transport = httpx.ASGITransport(app=app)

    mock_router.post("https://mock.commandcode/alpha/generate").mock(
        return_value=httpx.Response(
            200,
            text=_cc_lines(
                [
                    {"type": "text-delta", "text": "chunk"},
                    {"type": "finish", "finishReason": "stop"},
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )
    )

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-v4-flash",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )

    assert resp.status_code == 200
    body = resp.text
    # OpenAI SSE format: data: {...}\n\n ... data: [DONE]\n\n
    assert "data: " in body
    assert "data: [DONE]" in body
    # at least one content delta chunk present
    assert '"delta"' in body
    # parseable as OpenAI chunks
    payloads = [
        json.loads(line[6:])
        for line in body.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert any(
        c.get("choices", [{}])[0].get("delta", {}).get("content") == "chunk"
        for c in payloads
    )
    assert any(
        c.get("choices", [{}])[0].get("finish_reason") == "stop" for c in payloads
    )

# ---------------------------------------------------------------------------
# Unit tests — parse_commandcode_credentials
# ---------------------------------------------------------------------------


def test_parse_commandcode_credentials_direct_apikey() -> None:
    """Direct apiKey field (CC CLI default format)."""
    from openfusion.auth import parse_commandcode_credentials

    blob = json.dumps({"apiKey": "user_test_123", "userId": "abc"})
    assert parse_commandcode_credentials(blob) == "user_test_123"


def test_parse_commandcode_credentials_nested_oauth() -> None:
    """pi-agent OAuth store: {commandcode: {type:oauth, access:...}}."""
    from openfusion.auth import parse_commandcode_credentials

    blob = json.dumps({"commandcode": {"type": "oauth", "access": "tok_xyz"}})
    assert parse_commandcode_credentials(blob) == "tok_xyz"


def test_parse_commandcode_credentials_nested_api() -> None:
    """CC CLI credential record: {command-code: {type:api, key:...}}."""
    from openfusion.auth import parse_commandcode_credentials

    blob = json.dumps({"command-code": {"type": "api", "key": "k_abc"}})
    assert parse_commandcode_credentials(blob) == "k_abc"


def test_parse_commandcode_credentials_legacy_string() -> None:
    """Legacy plain string field: {commandcode: 'raw-token'}."""
    from openfusion.auth import parse_commandcode_credentials

    blob = json.dumps({"commandcode": "raw-token"})
    assert parse_commandcode_credentials(blob) == "raw-token"


def test_parse_commandcode_credentials_no_type_fallback() -> None:
    """Credential record without type falls back to key/access."""
    from openfusion.auth import parse_commandcode_credentials

    blob = json.dumps({"command-code": {"key": "fallback_key"}})
    assert parse_commandcode_credentials(blob) == "fallback_key"


def test_parse_commandcode_credentials_invalid_json_raises() -> None:
    from openfusion.auth import OAuthTransportError, parse_commandcode_credentials

    with pytest.raises(OAuthTransportError, match="not valid JSON"):
        parse_commandcode_credentials("not json")


def test_parse_commandcode_credentials_non_object_raises() -> None:
    from openfusion.auth import OAuthTransportError, parse_commandcode_credentials

    with pytest.raises(OAuthTransportError, match="expected JSON object"):
        parse_commandcode_credentials('"just a string"')


def test_parse_commandcode_credentials_empty_object_raises() -> None:
    from openfusion.auth import OAuthTransportError, parse_commandcode_credentials

    with pytest.raises(OAuthTransportError, match="no apiKey"):
        parse_commandcode_credentials("{}")


# ---------------------------------------------------------------------------
# E2E tests — commandcode_oauth dispatch
# ---------------------------------------------------------------------------


_CC_OAUTH_CREDS = json.dumps({"apiKey": "user_oauth_key_456", "userId": "uid"})

_CC_OAUTH_MEMBER = PanelMember(
    base_url="https://mock.commandcode",
    api_key=_CC_OAUTH_CREDS,
    model="deepseek/deepseek-v4-flash",
    label="cc-oauth-test",
    auth_type="commandcode_oauth",
)


@pytest.mark.asyncio
async def test_commandcode_oauth_dispatch_extracts_key_and_sends(
    mock_router,
) -> None:
    """commandcode_oauth extracts apiKey from blob and sends to /alpha/generate."""
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            text=_cc_lines(
                [
                    {"type": "text-delta", "text": "ok"},
                    {"type": "finish", "finishReason": "stop"},
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    mock_router.post("https://mock.commandcode/alpha/generate").mock(
        side_effect=handler
    )

    client = UpstreamClient()
    try:
        result = await client.chat_completion(
            _CC_OAUTH_MEMBER,
            {"messages": [{"role": "user", "content": "hi"}]},
            stream=False,
            phase="pass-through",
        )
    finally:
        await client.aclose()

    # apiKey extracted from blob, NOT the raw JSON blob
    assert captured["auth"] == "Bearer user_oauth_key_456"
    # CC envelope sent
    assert captured["body"]["params"]["model"] == "deepseek/deepseek-v4-flash"
    assert result["choices"][0]["message"]["content"] == "ok"


@pytest.mark.asyncio
async def test_commandcode_oauth_bad_creds_raises(mock_router) -> None:
    """Invalid credential blob raises UpstreamError via the dispatch."""
    bad_member = PanelMember(
        base_url="https://mock.commandcode",
        api_key="not-json",
        model="m",
        auth_type="commandcode_oauth",
    )
    client = UpstreamClient()
    try:
        with pytest.raises(UpstreamError, match="not valid JSON"):
            await client.chat_completion(
                bad_member,
                {"messages": [{"role": "user", "content": "hi"}]},
                stream=False,
            )
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_commandcode_oauth_stream_via_server(mock_router) -> None:
    """Server pass-through with commandcode_oauth: streaming returns OpenAI SSE."""
    cfg = OpenFusionConfig(
        strategy=Strategy.SELF_FUSION,
        panel=[
            PanelMember(
                base_url="https://mock.upstream/v1",
                api_key="panel-key",
                model="test-model",
                label="panel-a",
            )
        ],
        pass_through=PassThroughConfig(
            base_url="https://mock.upstream/v1",
            api_key="pass-key",
            model="pass-model",
        ),
        extra_pass_through=[_CC_OAUTH_MEMBER],
    )
    app = create_app(cfg)
    transport = httpx.ASGITransport(app=app)

    mock_router.post("https://mock.commandcode/alpha/generate").mock(
        return_value=httpx.Response(
            200,
            text=_cc_lines(
                [
                    {"type": "text-delta", "text": "hello"},
                    {"type": "finish", "finishReason": "stop"},
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )
    )

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-v4-flash",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )

    assert resp.status_code == 200
    assert "data: [DONE]" in resp.text
    assert '"hello"' in resp.text
