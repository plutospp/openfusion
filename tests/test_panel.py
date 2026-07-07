"""Panel gather tests."""

from __future__ import annotations

import json

import httpx
import pytest

from openfusion.config import (
    CompressorConfig,
    CostControlsConfig,
    OpenFusionConfig,
    PanelMember,
    SelfFusionConfig,
    Strategy,
    TimeoutsConfig,
)
from openfusion.errors import UpstreamError
from openfusion.panel import gather_panel
from openfusion.upstream import UpstreamClient


def _completion(content: str) -> dict:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


@pytest.mark.asyncio
async def test_gather_panel_all_succeed(mock_router) -> None:
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_completion("ok"))
    )
    config = OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[
            PanelMember(
                base_url="https://mock.upstream/v1",
                api_key="k",
                model="m1",
                label="a",
            ),
            PanelMember(
                base_url="https://mock.upstream/v1",
                api_key="k",
                model="m2",
                label="b",
            ),
        ],
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=15),
    )
    client = UpstreamClient()

    result = await gather_panel(
        {"messages": [{"role": "user", "content": "hi"}]},
        config,
        client,
    )

    assert len(result.responses) == 2
    assert not result.failures
    await client.aclose()


@pytest.mark.asyncio
async def test_gather_panel_degrades_on_member_failure(mock_router) -> None:
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(200, json=_completion("good")),
            httpx.Response(500, json={"error": {"message": "boom"}}),
        ]
    )
    config = OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[
            PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m1", label="a"),
            PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m2", label="b"),
        ],
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=15),
    )
    client = UpstreamClient()

    result = await gather_panel(
        {"messages": [{"role": "user", "content": "hi"}]},
        config,
        client,
    )

    assert len(result.responses) == 1
    assert len(result.failures) == 1
    await client.aclose()


@pytest.mark.asyncio
async def test_gather_panel_clamps_internal_max_tokens(mock_router) -> None:
    def upstream_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["max_tokens"] == 7
        return httpx.Response(200, json=_completion("ok"))

    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        side_effect=upstream_handler
    )
    config = OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[
            PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m1", label="a"),
        ],
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=15),
        cost_controls=CostControlsConfig(panel_max_tokens=7),
    )
    client = UpstreamClient()

    result = await gather_panel(
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 99},
        config,
        client,
    )

    assert len(result.responses) == 1
    await client.aclose()


@pytest.mark.asyncio
async def test_gather_panel_all_fail_raises(mock_router) -> None:
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        return_value=httpx.Response(500, json={"error": {"message": "down"}})
    )
    config = OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[
            PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m1", label="a"),
        ],
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=15),
    )
    client = UpstreamClient()

    with pytest.raises(UpstreamError, match="All panel members failed"):
        await gather_panel(
            {"messages": [{"role": "user", "content": "hi"}]},
            config,
            client,
        )
    await client.aclose()


@pytest.mark.asyncio
async def test_self_fusion_expands_members() -> None:
    from openfusion.panel import expand_panel_members

    config = OpenFusionConfig(
        strategy=Strategy.SELF_FUSION,
        self_fusion=SelfFusionConfig(n=3),
        panel=[
            PanelMember(
                base_url="https://mock.upstream/v1",
                api_key="k",
                model="solo",
                label="solo",
            ),
        ],
    )
    members = expand_panel_members(config)
    assert len(members) == 3
    assert members[0][1]["temperature"] == 0.3
    assert members[1][1]["temperature"] == 0.7


@pytest.mark.asyncio
async def test_gather_panel_strip_thinking_configurable(mock_router) -> None:
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json=_completion("<think>reasoning</think>my answer"),
        )
    )

    config_true = OpenFusionConfig(
        strategy=Strategy.PANEL,
        strip_thinking=True,
        panel=[PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m", label="a")],
    )
    client = UpstreamClient()
    try:
        res_true = await gather_panel({"messages": [{"role": "user", "content": "hi"}]}, config_true, client)
        assert res_true.responses[0].content == "my answer"

        config_false = OpenFusionConfig(
            strategy=Strategy.PANEL,
            strip_thinking=False,
            panel=[PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m", label="a")],
        )
        res_false = await gather_panel({"messages": [{"role": "user", "content": "hi"}]}, config_false, client)
        assert res_false.responses[0].content == "<think>reasoning</think>my answer"
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_gather_panel_reasoning_content_wrapping(mock_router) -> None:
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "my clean answer",
                            "reasoning_content": "my thoughts",
                        }
                    }
                ]
            },
        )
    )

    client = UpstreamClient()
    try:
        config_true = OpenFusionConfig(
            strategy=Strategy.PANEL,
            strip_thinking=True,
            panel=[PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m", label="a")],
        )
        res_true = await gather_panel({"messages": [{"role": "user", "content": "hi"}]}, config_true, client)
        assert res_true.responses[0].content == "my clean answer"

        config_false = OpenFusionConfig(
            strategy=Strategy.PANEL,
            strip_thinking=False,
            panel=[PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m", label="a")],
        )
        res_false = await gather_panel({"messages": [{"role": "user", "content": "hi"}]}, config_false, client)
        assert res_false.responses[0].content == "<think>\nmy thoughts\n</think>\n\nmy clean answer"
    finally:
        await client.aclose()

@pytest.mark.asyncio
async def test_gather_panel_skips_empty_api_keys(mock_router) -> None:
    # Set up one mock route for the active member. The empty member's base_url is never hit.
    mock_router.post("https://mock.active/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_completion("active_ok"))
    )

    config = OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[
            PanelMember(
                base_url="https://mock.active/v1",
                api_key="valid-key",
                model="m-active",
                label="active",
            ),
            PanelMember(
                base_url="https://mock.empty/v1",
                api_key="",  # Empty API key, should be skipped
                model="m-empty",
                label="empty",
            ),
            PanelMember(
                base_url="https://mock.whitespace/v1",
                api_key="   ",  # Whitespace key, should be skipped
                model="m-whitespace",
                label="whitespace",
            ),
        ],
    )

    client = UpstreamClient()
    try:
        res = await gather_panel({"messages": [{"role": "user", "content": "hi"}]}, config, client)
        # Should only contain the response from the active panel member
        assert len(res.responses) == 1
        assert res.responses[0].label == "active"
        assert res.responses[0].content == "active_ok"
        assert len(res.failures) == 0
    finally:
        await client.aclose()

@pytest.mark.asyncio
async def test_gather_panel_two_layer_strategy(mock_router) -> None:
    # We will verify that Layer 1 runs first, and Layer 2 runs with the L1 answers
    # injected in a clean/compact messages payload (no original long context).
    l1_called = []
    l2_called = []

    def l1_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        l1_called.append(body)
        return httpx.Response(200, json=_completion("l1_answer"))

    def l2_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        l2_called.append(body)
        return httpx.Response(200, json=_completion("l2_final_answer"))

    mock_router.post("https://mock.l1/v1/chat/completions").mock(side_effect=l1_handler)
    mock_router.post("https://mock.l2/v1/chat/completions").mock(side_effect=l2_handler)

    config = OpenFusionConfig(
        strategy=Strategy.TWO_LAYER,
        layer1_panel=[
            PanelMember(
                base_url="https://mock.l1/v1",
                api_key="k1",
                model="m-l1",
                label="l1-model",
            )
        ],
        layer2_panel=[
            PanelMember(
                base_url="https://mock.l2/v1",
                api_key="k2",
                model="m-l2",
                label="l2-model",
                # Force the per-model compact to truncate the 10k user message.
                # Without this, the fallback 128k context fits everything and
                # the truncation sentinel never appears in the L2 packet.
                max_input_tokens=2048,
            )
        ],
    )

    client = UpstreamClient()
    try:
        # Send a very long prompt to test compacting
        long_content = "X" * 10000 + "\n\nSummarize this."
        body = {
            "messages": [{"role": "user", "content": long_content}]
        }
        res = await gather_panel(body, config, client)

        # 1) Assert both layers called
        assert len(l1_called) == 1
        assert len(l2_called) == 1

        # 2) Layer 1 should get the original long content
        assert l1_called[0]["messages"][0]["content"] == long_content

        # 3) Layer 2 should get the compacted messages payload containing L1 output,
        # and its total length must be small (original 10000 chars truncated/compacted)
        l2_content = l2_called[0]["messages"][0]["content"]
        assert "l1_answer" in l2_content
        assert "[context truncated to fit" in l2_content  # per-model compact sentinel
        assert len(l2_content) < 6000  # verified small

        # 4) The final panel result should contain only the L2 response
        assert len(res.responses) == 1
        assert res.responses[0].label == "l2-model"
        assert res.responses[0].content == "l2_final_answer"
    finally:
        await client.aclose()

@pytest.mark.asyncio
async def test_gather_panel_two_layer_fallback(mock_router) -> None:
    # Verify that if layer1_panel is empty, two_layer strategy derives them
    # automatically from the main panel list.
    l1_called = []
    l2_called = []

    def l1_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        l1_called.append(body)
        return httpx.Response(200, json=_completion("minimax_output"))

    def l2_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        l2_called.append(body)
        return httpx.Response(200, json=_completion("agnes_output"))

    mock_router.post("https://mock.minimax/v1/chat/completions").mock(side_effect=l1_handler)
    mock_router.post("https://mock.agnes/v1/chat/completions").mock(side_effect=l2_handler)

    config = OpenFusionConfig(
        strategy=Strategy.TWO_LAYER,
        panel=[
            PanelMember(
                base_url="https://mock.minimax/v1",
                api_key="k1",
                model="MiniMax-M3",  # 1M model -> derived as Layer 1
                label="minimax",
            ),
            PanelMember(
                base_url="https://mock.gemini/v1",
                api_key="k-gemini",
                model="gemini-3.1-pro-preview",  # 1M model -> derived as Layer 1
                label="gemini-3.1-pro-preview",
            ),
            PanelMember(
                base_url="https://mock.agnes/v1",
                api_key="k2",
                model="agnes-2.0-flash",  # Non-1M model -> derived as Layer 2
                label="agnes",
            ),
        ],
    )

    client = UpstreamClient()
    try:
        mock_router.post("https://mock.gemini/v1/chat/completions").mock(
            side_effect=l1_handler
        )
        res = await gather_panel({"messages": [{"role": "user", "content": "hi"}]}, config, client)
        # Both 1M models hit Layer 1; only agnes hits Layer 2.
        assert len(l1_called) == 2
        assert len(l2_called) == 1
        l1_models = {call["model"] for call in l1_called}
        assert l1_models == {"MiniMax-M3", "gemini-3.1-pro-preview"}
        assert l2_called[0]["model"] == "agnes-2.0-flash"
        # Both L1 outputs are folded into the L2 synthesis packet.
        assert "minimax_output" in l2_called[0]["messages"][0]["content"]

        assert len(res.responses) == 1
        assert res.responses[0].label == "agnes"
        assert res.responses[0].content == "agnes_output"
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_two_layer_non_strict_l1_failure_drops_and_continues(mock_router) -> None:
    """strict_two_layer=False (default): one L1 member fails -> dropped, request continues."""
    l1_called: list[dict] = []
    l2_called: list[dict] = []

    def l1_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        l1_called.append(body)
        if body["model"] == "flaky-l1":
            return httpx.Response(503, json={"error": "upstream busy"})
        return httpx.Response(200, json=_completion(f"l1_{body['model']}"))

    def l2_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        l2_called.append(body)
        return httpx.Response(200, json=_completion("l2_final"))

    mock_router.post("https://mock.l1/v1/chat/completions").mock(side_effect=l1_handler)
    mock_router.post("https://mock.l2/v1/chat/completions").mock(side_effect=l2_handler)

    config = OpenFusionConfig(
        strategy=Strategy.TWO_LAYER,
        strict_two_layer=False,
        layer1_panel=[
            PanelMember(base_url="https://mock.l1/v1", api_key="k", model="good-l1", label="good"),
            PanelMember(base_url="https://mock.l1/v1", api_key="k", model="flaky-l1", label="flaky"),
        ],
        layer2_panel=[
            PanelMember(base_url="https://mock.l2/v1", api_key="k2", model="m-l2", label="l2"),
        ],
    )
    client = UpstreamClient()
    try:
        res = await gather_panel({"messages": [{"role": "user", "content": "hi"}]}, config, client)
        # L1: both members called; flaky dropped, only good survives.
        assert len(l1_called) == 2
        assert len(l2_called) == 1
        # L2 packet contains only the surviving L1 expert view.
        l2_text = l2_called[0]["messages"][0]["content"]
        assert "l1_good-l1" in l2_text
        assert "l1_flaky-l1" not in l2_text
        # Final result is the L2 synthesis.
        assert len(res.responses) == 1
        assert res.responses[0].label == "l2"
        # Failures are recorded for diagnostics (logged + counted in result.failures).
        assert any(f.label == "flaky" for f in res.failures)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_two_layer_strict_l1_failure_raises(mock_router) -> None:
    """strict_two_layer=True (legacy): any L1 failure hard-fails the request."""
    mock_router.post("https://mock.l1/v1/chat/completions").mock(
        return_value=httpx.Response(503, json={"error": "upstream busy"})
    )
    config = OpenFusionConfig(
        strategy=Strategy.TWO_LAYER,
        strict_two_layer=True,
        layer1_panel=[
            PanelMember(base_url="https://mock.l1/v1", api_key="k", model="m", label="bad"),
        ],
        layer2_panel=[
            PanelMember(base_url="https://mock.l2/v1", api_key="k2", model="m-l2", label="l2"),
        ],
    )
    client = UpstreamClient()
    try:
        with pytest.raises(UpstreamError, match="one or more Layer 1 members failed"):
            await gather_panel({"messages": [{"role": "user", "content": "hi"}]}, config, client)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_two_layer_non_strict_all_l1_fail_still_raises(mock_router) -> None:
    """strict_two_layer=False: if ALL L1 fail, still hard-fails (no survivors to synthesize from)."""
    mock_router.post("https://mock.l1/v1/chat/completions").mock(
        return_value=httpx.Response(503, json={"error": "upstream busy"})
    )
    config = OpenFusionConfig(
        strategy=Strategy.TWO_LAYER,
        strict_two_layer=False,
        layer1_panel=[
            PanelMember(base_url="https://mock.l1/v1", api_key="k", model="bad-a", label="a"),
            PanelMember(base_url="https://mock.l1/v1", api_key="k", model="bad-b", label="b"),
        ],
        layer2_panel=[
            PanelMember(base_url="https://mock.l2/v1", api_key="k2", model="m-l2", label="l2"),
        ],
    )
    client = UpstreamClient()
    try:
        with pytest.raises(UpstreamError, match="All Layer 1 panel members failed"):
            await gather_panel({"messages": [{"role": "user", "content": "hi"}]}, config, client)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_two_layer_non_strict_l2_failure_drops_and_continues(mock_router) -> None:
    """strict_two_layer=False: one L2 failure -> dropped, judge still synthesizes from survivors."""
    def l1_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_completion("l1_out"))

    def l2_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["model"] == "flaky-l2":
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, json=_completion(f"l2_{body['model']}"))

    mock_router.post("https://mock.l1/v1/chat/completions").mock(side_effect=l1_handler)
    mock_router.post("https://mock.l2/v1/chat/completions").mock(side_effect=l2_handler)

    config = OpenFusionConfig(
        strategy=Strategy.TWO_LAYER,
        strict_two_layer=False,
        layer1_panel=[
            PanelMember(base_url="https://mock.l1/v1", api_key="k", model="m-l1", label="l1"),
        ],
        layer2_panel=[
            PanelMember(base_url="https://mock.l2/v1", api_key="k2", model="good-l2", label="good"),
            PanelMember(base_url="https://mock.l2/v1", api_key="k2", model="flaky-l2", label="flaky"),
        ],
    )
    client = UpstreamClient()
    try:
        res = await gather_panel({"messages": [{"role": "user", "content": "hi"}]}, config, client)
        # L2 packet contained only l1_out (single L1 expert).
        # L2 panel: both called, only good survives.
        assert len(res.responses) == 1
        assert res.responses[0].label == "good"
        assert res.responses[0].content == "l2_good-l2"
        assert any(f.label == "flaky" for f in res.failures)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_two_layer_per_model_compact_truncates_only_small_context_l2(mock_router) -> None:
    """The per-L2-member compact must size the L2 packet to that member's
    max_input_tokens, not a global threshold. A large-context L2 keeps the
    full user task; a small-context L2 in the same panel gets head+tail
    truncated user content.
    """
    l1_called: list[dict] = []
    l2_called: list[dict] = []

    def l1_handler(request: httpx.Request) -> httpx.Response:
        l1_called.append(json.loads(request.content))
        return httpx.Response(200, json=_completion("l1 expert view"))

    def l2_handler(request: httpx.Request) -> httpx.Response:
        l2_called.append(json.loads(request.content))
        return httpx.Response(200, json=_completion("l2 final"))

    mock_router.post("https://mock.l1/v1/chat/completions").mock(side_effect=l1_handler)
    mock_router.post("https://mock.l2-big/v1/chat/completions").mock(side_effect=l2_handler)
    mock_router.post("https://mock.l2-small/v1/chat/completions").mock(side_effect=l2_handler)

    # 8k-char user message — fits a 128k-context L2, overflows a 2k-context L2.
    long_user = ("X" * 8000) + " QUESTION"
    config = OpenFusionConfig(
        strategy=Strategy.TWO_LAYER,
        strict_two_layer=False,
        layer1_panel=[
            PanelMember(base_url="https://mock.l1/v1", api_key="k", model="m-l1", label="l1"),
        ],
        layer2_panel=[
            PanelMember(
                base_url="https://mock.l2-big/v1",
                api_key="k2",
                model="big-ctx",
                label="big",
                max_input_tokens=131072,  # 128k — fits everything
            ),
            PanelMember(
                base_url="https://mock.l2-small/v1",
                api_key="k2",
                model="small-ctx",
                label="small",
                max_input_tokens=2048,  # 2k — forces truncation
            ),
        ],
    )
    client = UpstreamClient()
    try:
        await gather_panel(
            {"messages": [{"role": "user", "content": long_user}]},
            config,
            client,
        )
        # Group captured L2 calls by model to inspect each member's packet size.
        by_model: dict[str, dict] = {call["model"]: call for call in l2_called}
        # Big-context L2 must see the FULL user message (no truncation).
        big_pkt = by_model["big-ctx"]["messages"][0]["content"]
        assert long_user in big_pkt, "big-ctx L2 should receive the full user task"
        # Small-context L2 must see a head+tail TRUNCATED user task.
        small_pkt = by_model["small-ctx"]["messages"][0]["content"]
        assert long_user not in small_pkt, "small-ctx L2 should not see full user task"
        assert "[context truncated to fit" in small_pkt
        assert "l1 expert view" in small_pkt, "L1 answers must never be truncated"
        # L1 expert answers are preserved verbatim in both L2 packets.
        assert "l1 expert view" in big_pkt
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_two_layer_compressor_fires_for_oversized_user_msg(mock_router) -> None:
    """When a compressor is configured and the user message overflows the
    smallest L2 budget, ONE shared compressor call summarizes the user
    task. The compressed output replaces the head/tail truncation path and
    is passed to all L2 members.
    """
    l1_called: list[dict] = []
    l2_called: list[dict] = []
    compressor_called: list[dict] = []

    def l1_handler(request: httpx.Request) -> httpx.Response:
        l1_called.append(json.loads(request.content))
        return httpx.Response(200, json=_completion("l1 expert view"))

    def l2_handler(request: httpx.Request) -> httpx.Response:
        l2_called.append(json.loads(request.content))
        return httpx.Response(200, json=_completion("l2 final"))

    def compressor_handler(request: httpx.Request) -> httpx.Response:
        compressor_called.append(json.loads(request.content))
        # Return a short compressed version
        return httpx.Response(200, json=_completion("USER REQUEST (compressed): what is 2+2?"))

    mock_router.post("https://mock.l1/v1/chat/completions").mock(side_effect=l1_handler)
    mock_router.post("https://mock.l2/v1/chat/completions").mock(side_effect=l2_handler)
    mock_router.post("https://mock.compressor/v1/chat/completions").mock(
        side_effect=compressor_handler
    )

    # 8k user message; L2 has tiny 2k context — overflow, fires compressor.
    long_user = "X" * 8000 + " What is 2+2?"
    config = OpenFusionConfig(
        strategy=Strategy.TWO_LAYER,
        strict_two_layer=False,
        layer1_panel=[
            PanelMember(base_url="https://mock.l1/v1", api_key="k", model="m-l1", label="l1"),
        ],
        layer2_panel=[
            PanelMember(
                base_url="https://mock.l2/v1",
                api_key="k2",
                model="m-l2",
                label="l2",
                max_input_tokens=2048,  # 2k — would trigger truncation
            ),
        ],
        compressor=CompressorConfig(
            base_url="https://mock.compressor/v1",
            api_key="k-c",
            model="compressor-model",
            label="compressor",
        ),
    )
    client = UpstreamClient()
    try:
        await gather_panel(
            {"messages": [{"role": "user", "content": long_user}]},
            config,
            client,
        )
        # Compressor fired exactly once.
        assert len(compressor_called) == 1, "compressor should fire exactly once"
        # Compressor received the FULL user message (not pre-truncated).
        comp_content = compressor_called[0]["messages"][0]["content"]
        assert long_user in comp_content
        # L1 still got the FULL user message unchanged (compressor is L2-only).
        assert len(l1_called) == 1
        l1_user = l1_called[0]["messages"][0]["content"]
        assert l1_user == long_user
        # L2 received the COMPRESSED output, not the original long user msg
        # and not a head/tail truncated version (those would have the
        # truncation sentinel).
        assert len(l2_called) == 1
        l2_content = l2_called[0]["messages"][0]["content"]
        assert "USER REQUEST (compressed)" in l2_content
        assert long_user not in l2_content
        assert "[context truncated to fit" not in l2_content
        # L1 expert answer is still preserved in the L2 packet.
        assert "l1 expert view" in l2_content
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_two_layer_compressor_skipped_when_user_msg_fits(mock_router) -> None:
    """No compressor call when the user message fits the smallest L2 budget
    without truncation. Zero overhead in the common case.
    """
    l1_called: list[dict] = []
    l2_called: list[dict] = []
    compressor_called: list[dict] = []

    def l1_handler(request: httpx.Request) -> httpx.Response:
        l1_called.append(json.loads(request.content))
        return httpx.Response(200, json=_completion("l1 expert view"))

    def l2_handler(request: httpx.Request) -> httpx.Response:
        l2_called.append(json.loads(request.content))
        return httpx.Response(200, json=_completion("l2 final"))

    def compressor_handler(request: httpx.Request) -> httpx.Response:
        compressor_called.append(json.loads(request.content))
        return httpx.Response(200, json=_completion("should not have been called"))

    mock_router.post("https://mock.l1/v1/chat/completions").mock(side_effect=l1_handler)
    mock_router.post("https://mock.l2/v1/chat/completions").mock(side_effect=l2_handler)
    mock_router.post("https://mock.compressor/v1/chat/completions").mock(
        side_effect=compressor_handler
    )

    # Short user message (100 chars); L2 has 128k context — fits, no compression.
    short_user = "What is 2+2?"
    config = OpenFusionConfig(
        strategy=Strategy.TWO_LAYER,
        strict_two_layer=False,
        layer1_panel=[
            PanelMember(base_url="https://mock.l1/v1", api_key="k", model="m-l1", label="l1"),
        ],
        layer2_panel=[
            PanelMember(
                base_url="https://mock.l2/v1",
                api_key="k2",
                model="m-l2",
                label="l2",
                max_input_tokens=131072,  # 128k — fits
            ),
        ],
        compressor=CompressorConfig(
            base_url="https://mock.compressor/v1",
            api_key="k-c",
            model="compressor-model",
            label="compressor",
        ),
    )
    client = UpstreamClient()
    try:
        await gather_panel(
            {"messages": [{"role": "user", "content": short_user}]},
            config,
            client,
        )
        assert len(compressor_called) == 0, "compressor should NOT fire when user msg fits"
        assert len(l2_called) == 1
        l2_content = l2_called[0]["messages"][0]["content"]
        assert short_user in l2_content
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_two_layer_compressor_transport_error_falls_back_to_truncation(mock_router) -> None:
    """A compressor transport failure (timeout, connection error, etc.) must
    NOT crash the 1M MoA request. It should fall back to per-L2 head/tail
    truncation so the request still completes.
    """
    l1_called: list[dict] = []
    l2_called: list[dict] = []

    def l1_handler(request: httpx.Request) -> httpx.Response:
        l1_called.append(json.loads(request.content))
        return httpx.Response(200, json=_completion("l1 expert view"))

    def l2_handler(request: httpx.Request) -> httpx.Response:
        l2_called.append(json.loads(request.content))
        return httpx.Response(200, json=_completion("l2 final"))

    # Compressor endpoint: raise a transport-level error (read timeout).
    # respx's mock can raise exceptions in side_effect, which the client
    # surfaces as httpx.TransportError subclasses.
    def compressor_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("compressor timed out reading 1M-token input", request=request)

    mock_router.post("https://mock.l1/v1/chat/completions").mock(side_effect=l1_handler)
    mock_router.post("https://mock.l2/v1/chat/completions").mock(side_effect=l2_handler)
    mock_router.post("https://mock.compressor/v1/chat/completions").mock(
        side_effect=compressor_handler
    )

    long_user = "X" * 8000 + " What is 2+2?"
    config = OpenFusionConfig(
        strategy=Strategy.TWO_LAYER,
        strict_two_layer=False,
        layer1_panel=[
            PanelMember(base_url="https://mock.l1/v1", api_key="k", model="m-l1", label="l1"),
        ],
        layer2_panel=[
            PanelMember(
                base_url="https://mock.l2/v1",
                api_key="k2",
                model="m-l2",
                label="l2",
                max_input_tokens=2048,  # 2k — would force compression
            ),
        ],
        compressor=CompressorConfig(
            base_url="https://mock.compressor/v1",
            api_key="k-c",
            model="compressor-model",
            label="compressor",
        ),
    )
    client = UpstreamClient()
    try:
        # Should NOT raise — the compressor transport error must be caught
        # and the request must fall back to per-L2 head/tail truncation.
        res = await gather_panel(
            {"messages": [{"role": "user", "content": long_user}]},
            config,
            client,
        )
        # L1 still ran (unaffected by compressor failure).
        assert len(l1_called) == 1
        # L2 still ran with the fallback (truncated) user task.
        assert len(l2_called) == 1
        l2_content = l2_called[0]["messages"][0]["content"]
        # Fallback is the head/tail truncation sentinel (not the compressed output).
        assert "[context truncated to fit" in l2_content
        # L1 expert answer is preserved.
        assert "l1 expert view" in l2_content
        # The synthesis still completed (no exception escaped).
        assert len(res.responses) == 1
        assert res.responses[0].label == "l2"
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_gather_panel_total_timeout_drops_slow_member(mock_router) -> None:
    """A member that doesn't return before `timeouts.total_seconds` must be
    recorded as a MemberFailure rather than raising — survivors still synthesize.
    """
    import asyncio as _asyncio

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        # Sleep longer than total_seconds so the deadline expires first.
        await _asyncio.sleep(2.0)
        return httpx.Response(200, json=_completion("too-late"))

    def fast_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_completion("fast"))

    mock_router.post("https://mock.slow/v1/chat/completions").mock(side_effect=slow_handler)
    mock_router.post("https://mock.fast/v1/chat/completions").mock(side_effect=fast_handler)

    config = OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[
            PanelMember(
                base_url="https://mock.fast/v1", api_key="k", model="m-fast", label="fast",
            ),
            PanelMember(
                base_url="https://mock.slow/v1", api_key="k", model="m-slow", label="slow",
            ),
        ],
        timeouts=TimeoutsConfig(member_seconds=10, judge_seconds=10, total_seconds=0.3),
    )
    client = UpstreamClient()
    try:
        result = await gather_panel(
            {"messages": [{"role": "user", "content": "hi"}]},
            config,
            client,
        )
    finally:
        await client.aclose()

    assert [r.label for r in result.responses] == ["fast"]
    assert len(result.failures) == 1
    assert result.failures[0].label == "slow"
    assert "panel total timeout" in result.failures[0].reason


@pytest.mark.asyncio
async def test_gather_panel_total_timeout_all_slow_still_raises(mock_router) -> None:
    """If every member misses the deadline, the request hard-fails (no survivors)."""
    import asyncio as _asyncio

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        await _asyncio.sleep(2.0)
        return httpx.Response(200, json=_completion("too-late"))

    mock_router.post("https://mock.upstream/v1/chat/completions").mock(side_effect=slow_handler)

    config = OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[
            PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m1", label="a"),
        ],
        timeouts=TimeoutsConfig(member_seconds=10, judge_seconds=10, total_seconds=0.2),
    )
    client = UpstreamClient()
    try:
        with pytest.raises(UpstreamError, match="All panel members failed"):
            await gather_panel(
                {"messages": [{"role": "user", "content": "hi"}]},
                config,
                client,
            )
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_gather_panel_preserves_config_order_on_completion(mock_router) -> None:
    """`asyncio.wait` returns a set, so survivors must be reordered to match
    the input panel config — otherwise judge input and progress events are
    nondeterministic. Simulate unpredictable completion order by having the
    'slow' member respond first via a tiny per-handler delay.
    """
    import asyncio as _asyncio

    async def slow_first(request: httpx.Request) -> httpx.Response:
        # Finish well before total_seconds; intentionally respond FAST so the
        # 'slow'-labeled member completes first despite the label.
        await _asyncio.sleep(0.05)
        return httpx.Response(200, json=_completion("from-slow"))

    async def fast_later(request: httpx.Request) -> httpx.Response:
        await _asyncio.sleep(0.20)
        return httpx.Response(200, json=_completion("from-fast"))

    mock_router.post("https://mock.slow/v1/chat/completions").mock(side_effect=slow_first)
    mock_router.post("https://mock.fast/v1/chat/completions").mock(side_effect=fast_later)

    # Config order is [fast, slow] but completion order will be [slow, fast].
    config = OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[
            PanelMember(
                base_url="https://mock.fast/v1", api_key="k", model="m-fast", label="fast",
            ),
            PanelMember(
                base_url="https://mock.slow/v1", api_key="k", model="m-slow", label="slow",
            ),
        ],
        timeouts=TimeoutsConfig(member_seconds=10, judge_seconds=10, total_seconds=10),
    )
    client = UpstreamClient()
    try:
        result = await gather_panel(
            {"messages": [{"role": "user", "content": "hi"}]},
            config,
            client,
        )
    finally:
        await client.aclose()

    # Survivors must be reported in CONFIG order, not completion order.
    assert [r.label for r in result.responses] == ["fast", "slow"]
    assert [r.content for r in result.responses] == ["from-fast", "from-slow"]


@pytest.mark.asyncio
async def test_gather_panel_preserves_config_order_on_timeout_failures(mock_router) -> None:
    """`asyncio.wait` returns pending as a set — MemberFailure ordering must
    still match the input panel config so logs and "All panel members failed"
    error reasons are deterministic.
    """
    import asyncio as _asyncio

    async def slow(request: httpx.Request) -> httpx.Response:
        await _asyncio.sleep(2.0)
        return httpx.Response(200, json=_completion("too-late"))

    # Config order: [alpha, bravo, charlie]; all miss the deadline.
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(side_effect=slow)

    config = OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[
            PanelMember(
                base_url="https://mock.upstream/v1", api_key="k", model="m-a", label="alpha",
            ),
            PanelMember(
                base_url="https://mock.upstream/v1", api_key="k", model="m-b", label="bravo",
            ),
            PanelMember(
                base_url="https://mock.upstream/v1", api_key="k", model="m-c", label="charlie",
            ),
        ],
        timeouts=TimeoutsConfig(member_seconds=10, judge_seconds=10, total_seconds=0.2),
    )
    client = UpstreamClient()
    try:
        with pytest.raises(UpstreamError) as excinfo:
            await gather_panel(
                {"messages": [{"role": "user", "content": "hi"}]},
                config,
                client,
            )
        # Failure summary in the raised error must list members in config order.
        message = str(excinfo.value)
        alpha_at = message.find("alpha")
        bravo_at = message.find("bravo")
        charlie_at = message.find("charlie")
        assert alpha_at != -1 and bravo_at != -1 and charlie_at != -1
        assert alpha_at < bravo_at < charlie_at, (
            f"MemberFailure order not deterministic: {message!r}"
        )
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_gather_panel_notifies_on_member_for_deadline_timeouts(mock_router) -> None:
    """Tasks cancelled by `timeouts.total_seconds` never reach `run_member`'s
    success path, so streaming progress would silently drop them. Verify the
    panel emits an on_member failure event for every timed-out member.
    """
    import asyncio as _asyncio

    async def slow(request: httpx.Request) -> httpx.Response:
        await _asyncio.sleep(2.0)
        return httpx.Response(200, json=_completion("too-late"))

    def fast(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_completion("fast"))

    mock_router.post("https://mock.slow/v1/chat/completions").mock(side_effect=slow)
    mock_router.post("https://mock.fast/v1/chat/completions").mock(side_effect=fast)

    events: list[tuple[str, str, bool, str]] = []

    async def on_member(label: str, model: str, ok: bool, content: str) -> None:
        events.append((label, model, ok, content))

    config = OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[
            PanelMember(
                base_url="https://mock.fast/v1",
                api_key="k",
                model="m-fast",
                label="fast",
            ),
            PanelMember(
                base_url="https://mock.slow/v1",
                api_key="k",
                model="m-slow",
                label="slow",
            ),
        ],
        timeouts=TimeoutsConfig(member_seconds=10, judge_seconds=10, total_seconds=0.2),
    )
    client = UpstreamClient()
    try:
        result = await gather_panel(
            {"messages": [{"role": "user", "content": "hi"}]},
            config,
            client,
            on_member=on_member,
        )
    finally:
        await client.aclose()

    # The fast member must have produced a success event from run_member.
    success_events = [e for e in events if e[2] is True]
    assert len(success_events) == 1
    assert success_events[0][0] == "fast"
    assert success_events[0][1] == "m-fast"
    # The slow member's deadline timeout must produce a failure event
    # from _notify_deadline_failures with the right (label, model) metadata.
    timeout_events = [e for e in events if e[2] is False and e[0] == "slow"]
    assert len(timeout_events) == 1
    assert timeout_events[0][1] == "m-slow"
    assert timeout_events[0][3] == ""
    # Sanity: the panel still synthesized from the survivor.
    assert len(result.responses) == 1
    assert result.responses[0].label == "fast"


@pytest.mark.asyncio
async def test_empty_content_becomes_member_failure(mock_router) -> None:
    """An upstream response with empty extracted content must become a MemberFailure,
    not a phantom MemberResponse that poisons the judge prompt."""
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        side_effect=[
            # First member: empty content (e.g. unterminated <think> block)
            httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": ""}}]},
            ),
            # Second member: real answer so the panel degrades rather than hard-fails
            httpx.Response(200, json=_completion("valid answer")),
        ]
    )
    config = OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[
            PanelMember(
                base_url="https://mock.upstream/v1", api_key="k", model="m1", label="empty"
            ),
            PanelMember(
                base_url="https://mock.upstream/v1", api_key="k", model="m2", label="good"
            ),
        ],
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=15),
    )
    client = UpstreamClient()
    result = await gather_panel(
        {"messages": [{"role": "user", "content": "hi"}]},
        config,
        client,
    )
    # The empty member must be recorded as a failure
    assert len(result.responses) == 1
    assert result.responses[0].label == "good"
    assert len(result.failures) == 1
    assert result.failures[0].label == "empty"
    assert "empty" in result.failures[0].reason
    await client.aclose()
