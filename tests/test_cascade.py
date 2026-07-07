"""Cascade strategy tests."""

from __future__ import annotations

import json

import httpx
import pytest

from openfusion.config import (
    Aggregator,
    OpenFusionConfig,
    PanelMember,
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


def _cascade_config(
    n: int = 3,
    *,
    explicit_tiers: list[int] | None = None,
) -> OpenFusionConfig:
    members = []
    for i in range(n):
        tier = explicit_tiers[i] if explicit_tiers else None
        members.append(
            PanelMember(
                base_url="https://mock.upstream/v1",
                api_key="k",
                model=f"m{i + 1}",
                label=f"tier-{i + 1}",
                tier=tier,
            )
        )
    return OpenFusionConfig(
        strategy=Strategy.CASCADE,
        aggregator=Aggregator.JUDGE,
        panel=members,
        judge=None,  # auto-derived
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=30),
    )


@pytest.mark.asyncio
async def test_cascade_n2_no_intermediate_rungs(mock_router) -> None:
    """n=2 cascade: 2 proposals, no rungs, returns 2-element PanelResult."""
    call_log: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        msgs = body.get("messages", [])
        system_msg = msgs[0].get("content", "") if msgs else ""
        if "consolidating two candidate answers" in system_msg:
            call_log.append("rung")
        else:
            call_log.append(f"propose:{body.get('model', '?')}")
        return httpx.Response(200, json=_completion(f"answer-{call_log[-1]}"))

    mock_router.post("https://mock.upstream/v1/chat/completions").mock(side_effect=handler)

    config = _cascade_config(n=2)
    client = UpstreamClient()

    result = await gather_panel(
        {"messages": [{"role": "user", "content": "hi"}]},
        config,
        client,
    )

    assert len(result.responses) == 2
    assert "cascade" in result.responses[0].label.lower()
    assert not call_log.__contains__("rung"), f"Expected no rungs for n=2, got {call_log}"
    await client.aclose()


@pytest.mark.asyncio
async def test_cascade_n3_has_one_rung(mock_router) -> None:
    """n=3 cascade: 3 proposals, 1 rung (tier 2 merges P1+P2), returns [A1, P3]."""
    rung_calls: list[dict] = []
    propose_count: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        msgs = body.get("messages", [])
        system_msg = msgs[0].get("content", "") if msgs else ""
        if "consolidating two candidate answers" in system_msg:
            user_msg = msgs[1].get("content", "") if len(msgs) > 1 else ""
            rung_calls.append({"user_content": user_msg})
            return httpx.Response(200, json=_completion("merged-rung-1"))
        propose_count.append(1)
        return httpx.Response(200, json=_completion(f"propose-{len(propose_count)}"))

    mock_router.post("https://mock.upstream/v1/chat/completions").mock(side_effect=handler)

    config = _cascade_config(n=3)
    client = UpstreamClient()

    result = await gather_panel(
        {"messages": [{"role": "user", "content": "hi"}]},
        config,
        client,
    )

    assert len(rung_calls) == 1, f"Expected 1 rung for n=3, got {len(rung_calls)}"
    assert len(result.responses) == 2
    assert result.responses[0].content == "merged-rung-1"
    assert result.responses[1].content.startswith("propose-")
    await client.aclose()


@pytest.mark.asyncio
async def test_cascade_rung_prompt_contains_aggregate_and_proposal(mock_router) -> None:
    """Each rung prompt must contain the carried-forward aggregate + that tier's proposal."""
    rung_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        msgs = body.get("messages", [])
        system_msg = msgs[0].get("content", "") if msgs else ""
        if "consolidating two candidate answers" in system_msg:
            rung_bodies.append(json.loads(request.content))
        return httpx.Response(200, json=_completion("rung-output"))

    mock_router.post("https://mock.upstream/v1/chat/completions").mock(side_effect=handler)

    config = _cascade_config(n=3)
    client = UpstreamClient()

    await gather_panel(
        {"messages": [{"role": "user", "content": "hi"}]},
        config,
        client,
    )

    assert len(rung_bodies) == 1
    user_content = rung_bodies[0]["messages"][1]["content"]
    # The rung should contain both candidate answer sections.
    assert "Consolidated answer" in user_content or "###" in user_content
    # The proposal block must carry the resolved tier number, never "tier None"
    # (regression: positional tiers left member.tier unset, rendering "tier None").
    assert "tier 2" in user_content
    assert "tier None" not in user_content
    await client.aclose()


@pytest.mark.asyncio
async def test_cascade_skips_member_with_empty_api_key(mock_router) -> None:
    """A cascade member with an empty API key is skipped (no doomed call), and
    tiers/ladder are computed over the surviving members only."""
    call_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        call_models.append(body.get("model", "?"))
        return httpx.Response(200, json=_completion("ok"))

    mock_router.post("https://mock.upstream/v1/chat/completions").mock(side_effect=handler)

    # Middle member has no key → skipped; leaves a 2-member cascade (no rungs).
    members = [
        PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m1", label="t1"),
        PanelMember(base_url="https://mock.upstream/v1", api_key="", model="m2", label="t2"),
        PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m3", label="t3"),
    ]
    config = OpenFusionConfig(
        strategy=Strategy.CASCADE,
        aggregator=Aggregator.JUDGE,
        panel=members,
        judge=None,
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=30),
    )
    client = UpstreamClient()

    result = await gather_panel(
        {"messages": [{"role": "user", "content": "hi"}]},
        config,
        client,
    )

    # The keyless member never fired a request.
    assert "m2" not in call_models
    assert set(call_models) == {"m1", "m3"}
    # 2 survivors → 2-element PanelResult (cascade aggregate + top-tier proposal).
    assert len(result.responses) == 2
    await client.aclose()


@pytest.mark.asyncio
async def test_cascade_degradation_proposal_failure(mock_router) -> None:
    """P_2 fails: rung 2 skipped, aggregate carries P_1 forward."""
    responses = [
        httpx.Response(200, json=_completion("p1-ok")),  # tier 1
        httpx.Response(500, json={"error": {"message": "boom"}}),  # tier 2 fails
        httpx.Response(200, json=_completion("p3-ok")),  # tier 3
    ]
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(side_effect=responses)

    config = _cascade_config(n=3)
    client = UpstreamClient()

    result = await gather_panel(
        {"messages": [{"role": "user", "content": "hi"}]},
        config,
        client,
    )

    # P_2 failed so the rung for tier 2 is skipped. The aggregate is P_1.
    # The final result has 2 responses: [cascade aggregate = P_1, top-tier P_3].
    assert len(result.responses) == 2
    assert result.responses[0].content == "p1-ok"
    assert result.responses[1].content == "p3-ok"
    assert len(result.failures) >= 1
    await client.aclose()


@pytest.mark.asyncio
async def test_cascade_degradation_rung_failure(mock_router) -> None:
    """Rung aggregation call fails: carry prior aggregate forward."""
    call_count: list[int] = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        call_count[0] += 1
        body = json.loads(request.content)
        msgs = body.get("messages", [])
        system_msg = msgs[0].get("content", "") if msgs else ""
        # The rung call is the 4th call (after 3 proposals).
        if "consolidating two candidate answers" in system_msg:
            return httpx.Response(500, json={"error": {"message": "rung-boom"}})
        return httpx.Response(200, json=_completion(f"propose-{call_count[0]}"))

    mock_router.post("https://mock.upstream/v1/chat/completions").mock(side_effect=handler)

    config = _cascade_config(n=3)
    client = UpstreamClient()

    result = await gather_panel(
        {"messages": [{"role": "user", "content": "hi"}]},
        config,
        client,
    )

    # Rung failed; aggregate = P_1 carried forward. Result: [P_1, P_3].
    assert len(result.responses) == 2
    assert result.responses[0].content == "propose-1"
    await client.aclose()


@pytest.mark.asyncio
async def test_cascade_p1_failure_starts_at_survivor(mock_router) -> None:
    """P_1 fails: ladder starts at P_2 as the initial aggregate."""
    responses = [
        httpx.Response(500, json={"error": {"message": "p1-boom"}}),  # tier 1 fails
        httpx.Response(200, json=_completion("p2-ok")),  # tier 2
        httpx.Response(200, json=_completion("p3-ok")),  # tier 3
    ]
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(side_effect=responses)

    config = _cascade_config(n=3)
    client = UpstreamClient()

    result = await gather_panel(
        {"messages": [{"role": "user", "content": "hi"}]},
        config,
        client,
    )

    # P_1 failed, so aggregate starts at P_2. No rung (only 1 middle tier survived
    # and it's the aggregate itself). Result: [cascade=P_2, P_3].
    assert len(result.responses) == 2
    await client.aclose()


@pytest.mark.asyncio
async def test_cascade_all_proposals_fail_raises(mock_router) -> None:
    """All proposals fail → UpstreamError."""
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        return_value=httpx.Response(500, json={"error": {"message": "all-boom"}})
    )

    config = _cascade_config(n=3)
    client = UpstreamClient()

    with pytest.raises(UpstreamError, match="All panel members failed"):
        await gather_panel(
            {"messages": [{"role": "user", "content": "hi"}]},
            config,
            client,
        )
    await client.aclose()


@pytest.mark.asyncio
async def test_cascade_usage_accumulation(mock_router) -> None:
    """The cascade aggregate carries cumulative usage from proposals + rungs."""
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        msgs = body.get("messages", [])
        system_msg = msgs[0].get("content", "") if msgs else ""
        if "consolidating two candidate answers" in system_msg:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "rung"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "propose"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            },
        )

    mock_router.post("https://mock.upstream/v1/chat/completions").mock(side_effect=handler)

    config = _cascade_config(n=3)
    client = UpstreamClient()

    result = await gather_panel(
        {"messages": [{"role": "user", "content": "hi"}]},
        config,
        client,
    )

    cascade_agg = result.responses[0]
    assert cascade_agg.usage is not None
    # n=3: the single rung (tier 2) folds its own usage plus BOTH consumed
    # proposals — the carried aggregate P_1 (3/1/4) and the rung's own proposal
    # P_2 (3/1/4) — plus the rung call itself (10/5/15). P_3 is the separate
    # top-tier block, not part of the cascade aggregate.
    assert cascade_agg.usage["prompt_tokens"] == 16  # 3 + 3 + 10
    assert cascade_agg.usage["completion_tokens"] == 7  # 1 + 1 + 5
    assert cascade_agg.usage["total_tokens"] == 23  # 4 + 4 + 15
    await client.aclose()


def test_cascade_validation_min_members() -> None:
    """n=1 cascade is rejected at resolve_strategy_config."""
    from openfusion.config import resolve_strategy_config

    config = OpenFusionConfig(
        strategy=Strategy.CASCADE,
        aggregator=Aggregator.JUDGE,
        panel=[
            PanelMember(base_url="https://x", api_key="k", model="m1"),
        ],
    )
    with pytest.raises(ValueError, match="at least 2"):
        resolve_strategy_config(config)


def test_cascade_validation_requires_judge_aggregator() -> None:
    """cascade + aggregator: vote is rejected."""
    from openfusion.config import resolve_strategy_config

    config = OpenFusionConfig(
        strategy=Strategy.CASCADE,
        aggregator=Aggregator.VOTE,
        panel=[
            PanelMember(base_url="https://x", api_key="k", model="m1"),
            PanelMember(base_url="https://x", api_key="k", model="m2"),
        ],
    )
    with pytest.raises(ValueError, match="aggregator: judge"):
        resolve_strategy_config(config)
