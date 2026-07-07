"""Tests for Antigravity OAuth transport (auth_type=antigravity_oauth).

Verifies the dispatch in UpstreamClient.chat_completion sends to the
/v1internal:streamGenerateContent endpoint with correct headers/body,
and normalizes the response to OpenAI-compatible format.
"""

from __future__ import annotations

import json

import httpx
import pytest

from openfusion.config import AuthType, PanelMember
from openfusion.upstream import UpstreamClient


def _sse(obj: dict) -> str:
    """Build a single SSE data line from a dict."""
    return f"data: {json.dumps(obj)}\n\n"

_ANTIGRAVITY_CREDS = '{"token":"access-token-123","projectId":"my-project"}'


def _member() -> PanelMember:
    return PanelMember(
        base_url="https://cloudcode-pa.googleapis.com",
        api_key=_ANTIGRAVITY_CREDS,
        model="gemini-2.5-pro",
        label="antigravity",
        auth_type=AuthType.ANTIGRAVITY_OAUTH,
    )


@pytest.mark.asyncio
async def test_antigravity_non_stream_dispatches_to_v1internal(mock_router) -> None:
    """Non-streaming call hits the CCA endpoint and returns normalized OpenAI shape."""
    member = _member()
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            text=_sse(
                {
                    "response": {
                        "candidates": [
                            {
                                "content": {"parts": [{"text": "Hello from Gemini"}]},
                                "finishReason": "STOP",
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 8,
                            "candidatesTokenCount": 4,
                            "totalTokenCount": 12,
                        },
                    }
                }
            )
            + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    mock_router.post(
        "https://cloudcode-pa.googleapis.com/v1internal:streamGenerateContent?alt=sse"
    ).mock(side_effect=handler)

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
    assert "streamGenerateContent" in str(captured["url"])
    # Headers
    headers = captured["headers"]
    assert headers["authorization"] == "Bearer access-token-123"
    # Body is CCA format
    body = captured["body"]
    assert body["project"] == "my-project"
    assert body["model"] == member.model
    assert body["request"]["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]
    # Response normalized to OpenAI shape
    assert isinstance(result, dict)
    assert result["choices"][0]["message"]["content"] == "Hello from Gemini"
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["usage"]["total_tokens"] == 12


@pytest.mark.asyncio
async def test_antigravity_stream_normalizes_sse_chunks(mock_router) -> None:
    """Streaming dispatch normalizes Antigravity SSE to OpenAI delta chunks."""
    member = _member()
    sse_lines = [
        _sse({"response": {"candidates": [{"content": {"parts": [{"text": "Hello"}]}}]}}),
        _sse({"response": {"candidates": [{"content": {"parts": [{"text": " world"}]}}]}}),
        _sse({
            "response": {
                "candidates": [
                    {"content": {"parts": [{"text": ""}]}, "finishReason": "STOP"}
                ],
                "usageMetadata": {
                    "promptTokenCount": 8,
                    "candidatesTokenCount": 3,
                    "totalTokenCount": 11,
                },
            }
        }),
        "data: [DONE]\n\n",
    ]
    mock_router.post(
        "https://cloudcode-pa.googleapis.com/v1internal:streamGenerateContent?alt=sse"
    ).mock(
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

    text = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in chunks
        if c.get("choices") and "delta" in c["choices"][0]
    )
    assert text == "Hello world", f"got: {text}"
    # terminal chunk (empty text) must still carry finish_reason + usage
    last = chunks[-1]
    assert last["choices"][0]["finish_reason"] == "stop"
    assert last["usage"]["total_tokens"] == 11


@pytest.mark.asyncio
async def test_antigravity_bad_credentials_raises(mock_router) -> None:
    """Invalid JSON credentials raise UpstreamError."""
    member = PanelMember(
        base_url="https://cloudcode-pa.googleapis.com",
        api_key="not-valid-json",
        model="gemini-2.5-pro",
        auth_type=AuthType.ANTIGRAVITY_OAUTH,
    )
    client = UpstreamClient()
    try:
        with pytest.raises(Exception, match="invalid antigravity"):
            await client.chat_completion(
                member,
                {"messages": [{"role": "user", "content": "hi"}]},
                stream=False,
            )
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_antigravity_refreshes_expired_access_token(mock_router) -> None:
    """An expired access_token is refreshed via the Google token endpoint."""
    from openfusion import auth as auth_mod

    auth_mod._ANTIGRAVITY_TOKEN_CACHE.clear()
    creds = json.dumps(
        {
            "client_id": "cid-123",
            "client_secret": "GOCSPX-secret",
            "refresh_token": "rt-unique-refresh-1",
            "project_id": "proj-1",
            "access_token": "expired-tok",
            "expiry_date": 1,  # epoch ms in 1970 -> long expired
        }
    )
    member = PanelMember(
        base_url="https://cloudcode-pa.googleapis.com",
        api_key=creds,
        model="gemini-2.5-pro",
        label="antigravity",
        auth_type=AuthType.ANTIGRAVITY_OAUTH,
    )
    captured: dict[str, object] = {}

    mock_router.post("https://oauth2.googleapis.com/token").mock(
        return_value=httpx.Response(
            200, json={"access_token": "fresh-tok", "expires_in": 3599}
        )
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        return httpx.Response(
            200,
            text=(
                "data: {\"response\": {\"candidates\": ["
                "{\"content\": {\"parts\": [{\"text\": \"ok\"}]}, \"finishReason\": \"STOP\"}], "
                "\"usageMetadata\": {\"promptTokenCount\": 1, \"candidatesTokenCount\": 1, \"totalTokenCount\": 2}}}\n\n"
            ),
            headers={"content-type": "text/event-stream"},
        )

    mock_router.post(
        "https://cloudcode-pa.googleapis.com/v1internal:streamGenerateContent?alt=sse"
    ).mock(side_effect=handler)

    client = UpstreamClient()
    try:
        await client.chat_completion(
            member,
            {"messages": [{"role": "user", "content": "hi"}]},
            stream=False,
        )
    finally:
        await client.aclose()

    assert captured["headers"]["authorization"] == "Bearer fresh-tok"
    assert "rt-unique-refresh-1" in auth_mod._ANTIGRAVITY_TOKEN_CACHE


@pytest.mark.asyncio
async def test_antigravity_resolves_managed_project_when_absent(mock_router) -> None:
    """When project_id is absent, it is resolved via loadCodeAssist and used."""
    from openfusion import auth as auth_mod

    auth_mod._ANTIGRAVITY_TOKEN_CACHE.clear()
    auth_mod._ANTIGRAVITY_PROJECT_CACHE.clear()
    member = PanelMember(
        base_url="https://cloudcode-pa.googleapis.com",
        api_key=json.dumps(
            {
                "client_id": "cid",
                "client_secret": "GOCSPX-x",
                "refresh_token": "rt-mgp-1",
                "access_token": "expired",
                "expiry_date": 1,
            }
        ),  # no project_id -> resolved via loadCodeAssist
        model="gemini-2.5-flash",
        label="antigravity",
        auth_type=AuthType.ANTIGRAVITY_OAUTH,
    )
    captured: dict[str, object] = {}
    mock_router.post("https://oauth2.googleapis.com/token").mock(
        return_value=httpx.Response(
            200, json={"access_token": "fresh", "expires_in": 3599}
        )
    )
    mock_router.post(
        "https://cloudcode-pa.googleapis.com/v1internal:loadCodeAssist"
    ).mock(
        return_value=httpx.Response(
            200, json={"cloudaicompanionProject": "managed-proj-xyz"}
        )
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            text=_sse(
                {
                    "response": {
                        "candidates": [
                            {
                                "content": {"parts": [{"text": "ok"}]},
                                "finishReason": "STOP",
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 1,
                            "candidatesTokenCount": 1,
                            "totalTokenCount": 2,
                        },
                    }
                }
            )
            + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    mock_router.post(
        "https://cloudcode-pa.googleapis.com/v1internal:streamGenerateContent?alt=sse"
    ).mock(side_effect=handler)

    client = UpstreamClient()
    try:
        await client.chat_completion(
            member, {"messages": [{"role": "user", "content": "hi"}]}, stream=False
        )
    finally:
        await client.aclose()

    assert captured["body"]["project"] == "managed-proj-xyz"
    assert (
        "https://cloudcode-pa.googleapis.com|rt-mgp-1"
        in auth_mod._ANTIGRAVITY_PROJECT_CACHE
    )


@pytest.mark.asyncio
async def test_antigravity_non_stream_aggregates_multi_chunk_sse(mock_router) -> None:
    """Non-streaming call aggregates multiple raw SSE chunks into one response."""
    member = _member()
    sse = (
        _sse({"response": {"candidates": [{"content": {"parts": [{"text": "Hello"}]}}]}})
        + _sse({"response": {"candidates": [{"content": {"parts": [{"text": " world"}]}}]}})
        + _sse(
            {
                "response": {
                    "candidates": [
                        {"content": {"parts": [{"text": ""}]}, "finishReason": "STOP"}
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 5,
                        "candidatesTokenCount": 2,
                        "totalTokenCount": 7,
                    },
                }
            }
        )
        + "data: [DONE]\n\n"
    )
    mock_router.post(
        "https://cloudcode-pa.googleapis.com/v1internal:streamGenerateContent?alt=sse"
    ).mock(
        return_value=httpx.Response(
            200, text=sse, headers={"content-type": "text/event-stream"}
        )
    )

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

    assert result["choices"][0]["message"]["content"] == "Hello world"
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["usage"]["total_tokens"] == 7


@pytest.mark.asyncio
async def test_antigravity_stream_emits_usage_only_chunk(mock_router) -> None:
    """A usage-only SSE chunk (no candidates) still emits a chunk with usage + empty delta."""
    member = _member()
    sse = (
        _sse({"response": {"candidates": [{"content": {"parts": [{"text": "hi"}]}}]}})
        + _sse(
            {
                "response": {
                    "usageMetadata": {
                        "promptTokenCount": 2,
                        "candidatesTokenCount": 1,
                        "totalTokenCount": 3,
                    }
                }
            }
        )
        + "data: [DONE]\n\n"
    )
    mock_router.post(
        "https://cloudcode-pa.googleapis.com/v1internal:streamGenerateContent?alt=sse"
    ).mock(
        return_value=httpx.Response(
            200, text=sse, headers={"content-type": "text/event-stream"}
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
        chunks = [c async for c in stream]
        assert chunks[0]["choices"][0]["delta"] == {"content": "hi"}
        assert chunks[-1]["choices"][0]["delta"] == {}
        assert chunks[-1]["usage"]["total_tokens"] == 3
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_antigravity_non_stream_raises_on_empty_response(mock_router) -> None:
    """A non-streaming antigravity call that produces no visible text raises
    UpstreamError instead of silently returning an empty content string. This
    prevents the panel from logging "L1 ok len=0" and treating phantom
    answers as successful expert views.
    """
    member = _member()
    # HTTP 200, valid SSE format, but every chunk has empty text and no finish reason.
    sse = _sse({"response": {"candidates": [{"content": {"parts": [{"text": ""}]}}]}}) + "data: [DONE]\n\n"
    mock_router.post(
        "https://cloudcode-pa.googleapis.com/v1internal:streamGenerateContent?alt=sse"
    ).mock(
        return_value=httpx.Response(
            200, text=sse, headers={"content-type": "text/event-stream"}
        )
    )
    from openfusion.errors import UpstreamError
    client = UpstreamClient()
    try:
        with pytest.raises(UpstreamError, match="empty response"):
            await client.chat_completion(
                member,
                {"messages": [{"role": "user", "content": "hi"}]},
                stream=False,
                phase="panel",
            )
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_antigravity_non_stream_raises_on_error_payload(mock_router) -> None:
    """A bare JSON error payload (no SSE wrapper, no candidates) raises
    UpstreamError with the upstream message instead of being silently merged
    into an empty response.
    """
    member = _member()
    err = {
        "error": {
            "code": 429,
            "message": "You have exhausted your capacity on this model. Your quota will reset after 30s.",
            "status": "RESOURCE_EXHAUSTED",
        }
    }
    sse = _sse(err) + "data: [DONE]\n\n"
    mock_router.post(
        "https://cloudcode-pa.googleapis.com/v1internal:streamGenerateContent?alt=sse"
    ).mock(
        return_value=httpx.Response(
            200, text=sse, headers={"content-type": "text/event-stream"}
        )
    )
    from openfusion.errors import UpstreamError
    client = UpstreamClient()
    try:
        with pytest.raises(UpstreamError, match="antigravity returned an error"):
            await client.chat_completion(
                member,
                {"messages": [{"role": "user", "content": "hi"}]},
                stream=False,
                phase="panel",
            )
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_antigravity_merge_raises_on_error_only_payload() -> None:
    """Unit test: merge_antigravity_sse_chunks raises UpstreamError when the
    only chunks carry an `error` field and no visible text was extracted.
    """
    from openfusion.auth import merge_antigravity_sse_chunks
    from openfusion.errors import UpstreamError
    err_chunk = {"error": {"code": 429, "message": "quota exhausted"}}
    with pytest.raises(UpstreamError, match="quota exhausted"):
        merge_antigravity_sse_chunks([err_chunk])
    # Mixed: error chunk + valid text chunk — should NOT raise, text wins.
    valid_chunk = {"response": {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}}
    merged = merge_antigravity_sse_chunks([err_chunk, valid_chunk])
    assert merged["response"]["candidates"][0]["content"]["parts"][0]["text"] == "ok"
