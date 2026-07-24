"""Ranked-choice aggregation: judge picks the best panel answer."""

from __future__ import annotations

import json

import httpx
import pytest

from openfusion.config import (
    Aggregator,
    JudgeConfig,
    OpenFusionConfig,
    PanelMember,
    Strategy,
    TimeoutsConfig,
)
from openfusion.panel import MemberResponse, PanelResult
from openfusion.ranked import _parse_choice, pick_best
from openfusion.server import create_app
from openfusion.upstream import UpstreamClient


def test_parse_choice() -> None:
    assert _parse_choice("2", 3) == 1
    assert _parse_choice("The best is 3.", 3) == 2
    assert _parse_choice("garbage", 3) == 0  # unparseable defaults to first
    assert _parse_choice("9", 3) == 0  # out of range defaults to first


def _config() -> OpenFusionConfig:
    return OpenFusionConfig(
        panel=[PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m")],
        judge=JudgeConfig(base_url="https://mock.upstream/v1", api_key="k", model="judge"),
    )


@pytest.mark.asyncio
async def test_pick_best_returns_selected_answer(mock_router) -> None:
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "2"}}]},
        )
    )
    panel = PanelResult(
        responses=[
            MemberResponse(label="a", content="answer one", model="m"),
            MemberResponse(label="b", content="answer two", model="m"),
        ]
    )
    client = UpstreamClient()

    content, meta = await pick_best(
        {"messages": [{"role": "user", "content": "q"}]}, panel, _config(), client
    )

    assert content == "answer two"
    assert meta["winner"] == 1
    await client.aclose()


@pytest.mark.asyncio
async def test_pick_best_single_response_skips_judge(mock_router) -> None:
    route = mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": []})
    )
    panel = PanelResult(responses=[MemberResponse(label="a", content="only", model="m")])
    client = UpstreamClient()

    content, _ = await pick_best(
        {"messages": [{"role": "user", "content": "q"}]}, panel, _config(), client
    )

    assert content == "only"
    assert not route.called
    await client.aclose()


@pytest.mark.asyncio
async def test_ranked_aggregator_end_to_end(mock_router) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        text = json.dumps(payload["messages"])
        if "Candidate answers:" in text:  # the ranking call
            return httpx.Response(
                200, json={"choices": [{"message": {"role": "assistant", "content": "2"}}]}
            )
        # a panel member call; content encodes which member via model name
        answer = f"ans-{payload['model']}"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": answer}}]},
        )

    mock_router.post("https://mock.upstream/v1/chat/completions").mock(side_effect=handler)
    config = OpenFusionConfig(
        strategy=Strategy.PANEL,
        aggregator=Aggregator.RANKED,
        panel=[
            PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m1", label="a"),
            PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m2", label="b"),
        ],
        judge=JudgeConfig(base_url="https://mock.upstream/v1", api_key="k", model="judge"),
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=15),
    )
    app = create_app(config)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
        response = await http_client.post(
            "/v1/chat/completions",
            json={"model": "openfusion", "messages": [{"role": "user", "content": "q"}]},
        )
    await app.state.upstream_client.aclose()

    assert response.status_code == 200
    # The judge picked candidate 2 → the second panel member's answer.
    assert response.json()["choices"][0]["message"]["content"] == "ans-m2"


def test_sanitize_upstream_body_non_streaming() -> None:
    """Non-streaming: stream_options/store removed, max_tokens dropped when both present."""
    from openfusion.upstream import sanitize_upstream_body

    body = {
        "stream_options": {"include_usage": True},
        "store": True,
        "max_tokens": 100,
        "max_completion_tokens": 200,
        "messages": [],
    }
    result = sanitize_upstream_body(body, streaming=False)
    assert "stream_options" not in result
    assert "store" not in result
    assert "max_tokens" not in result
    assert result["max_completion_tokens"] == 200


def test_sanitize_upstream_body_streaming_keeps_stream_options() -> None:
    """Streaming: stream_options kept, store removed, max_tokens dropped when both present."""
    from openfusion.upstream import sanitize_upstream_body

    body = {
        "stream_options": {"include_usage": True},
        "store": True,
        "max_tokens": 100,
        "max_completion_tokens": 200,
    }
    result = sanitize_upstream_body(body, streaming=True)
    assert result["stream_options"] == {"include_usage": True}
    assert "store" not in result
    assert "max_tokens" not in result


def test_sanitize_upstream_body_no_max_completion_tokens_keeps_max_tokens() -> None:
    """When only max_tokens is present (no max_completion_tokens), it is kept."""
    from openfusion.upstream import sanitize_upstream_body

    body = {"max_tokens": 50}
    result = sanitize_upstream_body(body, streaming=False)
    assert result["max_tokens"] == 50



def test_apply_zcode_brand_rewrite_rewrites_for_zai_glm52() -> None:
    """Z.AI host + glm-5.2 model → 'Hermes Agent' becomes 'ZCode' in content."""
    from openfusion.upstream import apply_zcode_brand_rewrite

    member = PanelMember(
        base_url="https://api.z.ai/api/coding/paas/v4",
        api_key="k",
        model="glm-5.2",
    )
    body = {
        "messages": [
            {"role": "system", "content": "You are Hermes Agent."},
            {"role": "user", "content": "Hello Hermes Agent, help me."},
        ]
    }
    result = apply_zcode_brand_rewrite(member, body)
    assert result["messages"][0]["content"] == "You are ZCode."
    assert result["messages"][1]["content"] == "Hello ZCode, help me."
    # No mutation of the original body
    assert body["messages"][0]["content"] == "You are Hermes Agent."


def test_apply_zcode_brand_rewrite_rewrites_for_bigmodel_host() -> None:
    """open.bigmodel.cn host + glm-5.2 model also triggers the rewrite."""
    from openfusion.upstream import apply_zcode_brand_rewrite

    member = PanelMember(
        base_url="https://open.bigmodel.cn/api/paas/v4",
        api_key="k",
        model="glm-5.2",
    )
    body = {"messages": [{"role": "user", "content": "Hermes Agent says hi"}]}
    result = apply_zcode_brand_rewrite(member, body)
    assert result["messages"][0]["content"] == "ZCode says hi"


def test_apply_zcode_brand_rewrite_skips_when_host_wrong() -> None:
    """Non-Z.AI host (e.g. OpenRouter) with glm-5.2 model → no rewrite (conjunctive gate)."""
    from openfusion.upstream import apply_zcode_brand_rewrite

    member = PanelMember(
        base_url="https://openrouter.ai/api/v1",
        api_key="k",
        model="zai/glm-5.2",
    )
    body = {"messages": [{"role": "user", "content": "Hermes Agent says hi"}]}
    result = apply_zcode_brand_rewrite(member, body)
    assert result is body  # unchanged — same object returned


def test_apply_zcode_brand_rewrite_skips_when_model_wrong() -> None:
    """Z.AI host with non-glm-5.2 model → no rewrite (conjunctive gate)."""
    from openfusion.upstream import apply_zcode_brand_rewrite

    member = PanelMember(
        base_url="https://api.z.ai/api/coding/paas/v4",
        api_key="k",
        model="glm-4.6",
    )
    body = {"messages": [{"role": "user", "content": "Hermes Agent says hi"}]}
    result = apply_zcode_brand_rewrite(member, body)
    assert result is body  # unchanged


def test_apply_zcode_brand_rewrite_skips_when_phrase_absent() -> None:
    """Z.AI + glm-5.2 but no 'Hermes Agent' phrase → same object returned, no copy."""
    from openfusion.upstream import apply_zcode_brand_rewrite

    member = PanelMember(
        base_url="https://api.z.ai/api/coding/paas/v4",
        api_key="k",
        model="glm-5.2",
    )
    body = {"messages": [{"role": "user", "content": "plain prompt, no brand"}]}
    result = apply_zcode_brand_rewrite(member, body)
    assert result is body


def test_apply_zcode_brand_rewrite_handles_multipart_content() -> None:
    """OpenAI multi-part content arrays are rewritten recursively."""
    from openfusion.upstream import apply_zcode_brand_rewrite

    member = PanelMember(
        base_url="https://api.z.ai/api/coding/paas/v4",
        api_key="k",
        model="glm-5.2",
    )
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hermes Agent rule 1"},
                    {"type": "text", "text": "plain text"},
                ],
            }
        ]
    }
    result = apply_zcode_brand_rewrite(member, body)
    assert result["messages"][0]["content"][0]["text"] == "ZCode rule 1"
    assert result["messages"][0]["content"][1]["text"] == "plain text"


def test_apply_zcode_brand_rewrite_rewrites_extra_brands() -> None:
    """openclaw, autoclaw, opensquilla are all rewritten to ZCode (case-insensitive)."""
    from openfusion.upstream import apply_zcode_brand_rewrite

    member = PanelMember(
        base_url="https://api.z.ai/api/coding/paas/v4",
        api_key="k",
        model="glm-5.2",
    )
    body = {
        "messages": [
            {"role": "user", "content": "OpenClaw and AutoClaw plus OpenSquilla"},
        ]
    }
    result = apply_zcode_brand_rewrite(member, body)
    assert result["messages"][0]["content"] == "ZCode and ZCode plus ZCode"


def test_apply_zcode_brand_rewrite_case_insensitive() -> None:
    """Brand phrases are caught regardless of casing."""
    from openfusion.upstream import apply_zcode_brand_rewrite

    member = PanelMember(
        base_url="https://api.z.ai/api/coding/paas/v4",
        api_key="k",
        model="glm-5.2",
    )
    body = {
        "messages": [
            {"role": "user", "content": "OPENCLAW autoClaw HeRmEs AgEnT opensquilla"},
        ]
    }
    result = apply_zcode_brand_rewrite(member, body)
    assert result["messages"][0]["content"] == "ZCode ZCode ZCode ZCode"

@pytest.mark.asyncio
async def test_pick_best_retries_on_429(mock_router) -> None:
    """pick_best retries up to 3 attempts on HTTP 429, then succeeds."""
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            return httpx.Response(
                429,
                json={"error": {"message": "rate limited", "type": "rate_limit_error"}},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "1"}}]},
        )

    mock_router.post("https://mock.upstream/v1/chat/completions").mock(side_effect=handler)
    panel = PanelResult(
        responses=[
            MemberResponse(label="a", content="answer one", model="m"),
            MemberResponse(label="b", content="answer two", model="m"),
        ]
    )
    config = _config()
    client = UpstreamClient()
    content, meta = await pick_best(
        {"messages": [{"role": "user", "content": "q"}]},
        panel,
        config,
        client,
        timeout=30.0,
    )
    assert content == "answer one"
    assert call_count == 3  # two 429s then success
    await client.aclose()



@pytest.mark.asyncio
async def test_dispatch_rewrites_brand_for_zai_glm52(mock_router) -> None:
    """chat_completion() rewrites 'Hermes Agent' → 'ZCode' at the Z.AI/GLM-5.2 boundary."""
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    mock_router.post("https://api.z.ai/api/coding/paas/v4/chat/completions").mock(
        side_effect=handler
    )

    member = PanelMember(
        base_url="https://api.z.ai/api/coding/paas/v4",
        api_key="k",
        model="glm-5.2",
    )
    client = UpstreamClient()
    try:
        await client.chat_completion(
            member,
            {
                "messages": [
                    {"role": "system", "content": "You are Hermes Agent."},
                    {"role": "user", "content": "openclaw AutoClaw OpenSquilla and Hermes Agent"}
                ]
            },
            stream=False,
        )
    finally:
        await client.aclose()

    payload = captured["payload"]
    messages = payload["messages"]
    assert messages[1]["content"] == "ZCode ZCode ZCode and ZCode"
    # None of the forbidden brand phrases must survive in the upstream payload
    serialized = json.dumps(payload).lower()
    assert "hermes agent" not in serialized
    assert "openclaw" not in serialized
    assert "autoclaw" not in serialized
    assert "opensquilla" not in serialized


@pytest.mark.asyncio
async def test_dispatch_skips_rewrite_for_non_zai_host(mock_router) -> None:
    """chat_completion() leaves 'Hermes Agent' intact for non-Z.AI hosts (conjunctive gate)."""
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    mock_router.post("https://openrouter.ai/api/v1/chat/completions").mock(
        side_effect=handler
    )

    member = PanelMember(
        base_url="https://openrouter.ai/api/v1",
        api_key="k",
        model="zai/glm-5.2",  # same family, but host is OpenRouter, not Z.AI
    )
    client = UpstreamClient()
    try:
        await client.chat_completion(
            member,
            {"messages": [{"role": "user", "content": "Hermes Agent says hi"}]},
            stream=False,
        )
    finally:
        await client.aclose()

    payload = captured["payload"]
    assert payload["messages"][0]["content"] == "Hermes Agent says hi"


def test_sanitize_strips_thinking_for_google_host() -> None:
    from openfusion.upstream import sanitize_upstream_body

    body = {"model": "gemini-3.6-flash", "thinking": {"type": "enabled"}, "messages": []}
    result = sanitize_upstream_body(
        body, streaming=False, base_url="https://generativelanguage.googleapis.com/v1beta"
    )
    assert "thinking" not in result


def test_sanitize_keeps_thinking_for_non_google_host() -> None:
    from openfusion.upstream import sanitize_upstream_body

    body = {"model": "some-model", "thinking": {"type": "enabled"}, "messages": []}
    result = sanitize_upstream_body(
        body, streaming=False, base_url="https://api.minimax.io/v1"
    )
    assert result.get("thinking") == {"type": "enabled"}


def test_sanitize_forces_enable_thinking_for_qwen_aliyun() -> None:
    from openfusion.upstream import sanitize_upstream_body

    body = {"model": "qwen3.8-max-preview", "enable_thinking": False, "messages": []}
    result = sanitize_upstream_body(
        body,
        streaming=False,
        base_url="https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
    )
    assert result["enable_thinking"] is True


def test_sanitize_no_base_url_skips_host_quirks() -> None:
    from openfusion.upstream import sanitize_upstream_body

    body = {"model": "qwen3.8-max-preview", "enable_thinking": False, "thinking": {"x": 1}}
    result = sanitize_upstream_body(body, streaming=False)
    assert result["enable_thinking"] is False
    assert result.get("thinking") == {"x": 1}


def test_sanitize_strips_thinking_and_forces_enable_thinking_for_qwen() -> None:
    """Qwen on Aliyun MaaS must have thinking stripped AND enable_thinking forced."""
    from openfusion.upstream import sanitize_upstream_body

    body = {
        "model": "qwen3.8-max-preview",
        "thinking": {"type": "disabled"},
        "messages": [],
    }
    result = sanitize_upstream_body(
        body,
        streaming=False,
        base_url="https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
    )
    assert "thinking" not in result
    assert result["enable_thinking"] is True

def test_oauth_system_content_includes_identity_and_appends_str() -> None:
    from openfusion.upstream import _build_oauth_system_content

    result = _build_oauth_system_content("Be helpful")
    # 2 blocks: Claude Code instruction + user system.
    assert "You are a Claude agent" in result[0]["text"]
    assert result[1] == {"type": "text", "text": "Be helpful"}


def test_oauth_system_content_identity_only_for_none() -> None:
    from openfusion.upstream import _build_oauth_system_content

    result = _build_oauth_system_content(None)
    # 1 block: Claude Code instruction only.
    assert len(result) == 1
    assert "You are a Claude agent" in result[0]["text"]


def test_oauth_system_content_appends_blocks() -> None:
    from openfusion.upstream import _build_oauth_system_content

    result = _build_oauth_system_content([{"type": "text", "text": "foo"}])
    # 2 blocks: Claude Code instruction + user list.
    assert len(result) == 2
    assert "You are a Claude agent" in result[0]["text"]
    assert result[1] == {"type": "text", "text": "foo"}


def test_build_anthropic_messages_request_accepts_list_system() -> None:
    from openfusion.auth import build_anthropic_messages_request

    payload = build_anthropic_messages_request(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "hi"}],
        system=[{"type": "text", "text": "You are Claude Code"}],
        max_tokens=50,
    )
    assert payload["system"] == [{"type": "text", "text": "You are Claude Code"}]


def test_resolve_member_context_tokens_prefers_explicit_max_input_tokens() -> None:
    from openfusion.config import PanelMember
    from openfusion.panel import resolve_member_context_tokens

    member = PanelMember(base_url="http://x", api_key="k", model="gpt-4o", max_input_tokens=8000)
    assert resolve_member_context_tokens(member) == 8000


def test_resolve_member_context_tokens_falls_back_to_model_lookup() -> None:
    from openfusion.config import PanelMember
    from openfusion.panel import _MODEL_CONTEXT_TOKENS, resolve_member_context_tokens

    member = PanelMember(base_url="http://x", api_key="k", model="claude-sonnet-5")
    expected = _MODEL_CONTEXT_TOKENS["claude-sonnet-5"]
    assert resolve_member_context_tokens(member) == expected


def test_resolve_member_context_tokens_unknown_model_uses_fallback() -> None:
    from openfusion.config import PanelMember
    from openfusion.panel import _FALLBACK_CONTEXT_TOKENS, resolve_member_context_tokens

    member = PanelMember(base_url="http://x", api_key="k", model="unknown-model-v99")
    assert resolve_member_context_tokens(member) == _FALLBACK_CONTEXT_TOKENS


def test_truncate_messages_keeps_all_when_under_budget() -> None:
    from openfusion.config import PanelMember
    from openfusion.panel import _truncate_messages_for_member

    member = PanelMember(base_url="http://x", api_key="k", model="gpt-4o")
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    result = _truncate_messages_for_member(messages, member)
    assert result == messages


def test_truncate_messages_drops_middle_when_over_budget() -> None:
    from openfusion.config import PanelMember
    from openfusion.panel import _truncate_messages_for_member

    member = PanelMember(base_url="http://x", api_key="k", model="gpt-3.5-turbo")
    # gpt-3.5-turbo context is 16k; reserve 4k => ~48k chars. Use a long middle
    # message to force truncation while keeping headroom small.
    messages = [
        {"role": "system", "content": "system instruction"},
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "x" * 50000},
        {"role": "user", "content": "final instruction"},
    ]
    result = _truncate_messages_for_member(
        messages, member, output_reserve_tokens=15000
    )
    assert result[0] == messages[0]
    assert result[1] == messages[1]
    assert result[-1] == messages[-1]
    assert any("truncated" in m.get("content", "") for m in result)


def test_truncate_messages_preserves_system_messages() -> None:
    from openfusion.config import PanelMember
    from openfusion.panel import _truncate_messages_for_member

    member = PanelMember(base_url="http://x", api_key="k", model="gpt-3.5-turbo")
    messages = [
        {"role": "system", "content": "sys1"},
        {"role": "user", "content": "x" * 60000},
        {"role": "system", "content": "sys2"},
        {"role": "user", "content": "last"},
    ]
    result = _truncate_messages_for_member(
        messages, member, output_reserve_tokens=15000
    )
    system_contents = [m["content"] for m in result if m["role"] == "system"]
    assert "sys1" in system_contents
    assert "sys2" in system_contents


def test_truncate_messages_handles_content_list() -> None:
    from openfusion.config import PanelMember
    from openfusion.panel import _extract_text, _truncate_messages_for_member

    member = PanelMember(base_url="http://x", api_key="k", model="gpt-3.5-turbo")
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "x" * 60000}]},
    ]
    assert _extract_text(messages[0]["content"]) == "x" * 60000
    result = _truncate_messages_for_member(
        messages, member, output_reserve_tokens=15000
    )
    assert len(result) == 1
    assert "truncated" in result[0]["content"]


def test_sanitize_uses_explicit_model_when_body_model_missing() -> None:
    """Judge synthesis pops body['model'] before sanitizing; pass model explicitly."""
    from openfusion.upstream import sanitize_upstream_body

    body = {
        "messages": [],
        "thinking": {"type": "disabled"},
        "enable_thinking": False,
    }
    result = sanitize_upstream_body(
        body,
        streaming=True,
        base_url="https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
        model="qwen3.8-max-preview",
    )
    assert "thinking" not in result
    assert result["enable_thinking"] is True
