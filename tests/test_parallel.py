"""End-to-end tests for the PARALLEL fusion strategy."""

from __future__ import annotations

import httpx
import pytest

from openfusion.config import (
    JudgeConfig,
    OpenFusionConfig,
    PanelMember,
    Strategy,
    TimeoutsConfig,
    resolve_strategy_config,
)
from openfusion.overrides import apply_overrides
from openfusion.panel import MemberResponse, PanelResult, gather_panel
from openfusion.synthesize import build_judge_messages
from openfusion.upstream import UpstreamClient

_URL = "https://mock.upstream/v1"


def _completion(content: str) -> dict:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _member(model: str, label: str, *, tier: int | None = None) -> PanelMember:
    return PanelMember(base_url=_URL, api_key="k", model=model, label=label, tier=tier)


def _three_member_config(*, judge: JudgeConfig | None = None) -> OpenFusionConfig:
    """3-member positional-tier panel, no explicit judge by default."""
    return OpenFusionConfig(
        strategy=Strategy.PARALLEL,
        panel=[
            _member("m-low", "low"),
            _member("m-mid", "mid"),
            _member("m-high", "high"),
        ],
        judge=judge,
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=15),
    )


# ---------------------------------------------------------------------------
# 1. Auto-derive judge from highest positional tier
# ---------------------------------------------------------------------------

def test_parallel_auto_derives_judge_from_highest_tier() -> None:
    cfg = _three_member_config()
    resolved = resolve_strategy_config(cfg)
    # Positional tiers: index 0→tier 1, index 1→tier 2, index 2→tier 3 (highest)
    assert resolved.judge is not None
    assert resolved.judge.model == cfg.panel[2].model


# ---------------------------------------------------------------------------
# 2. Explicit judge is not overwritten
# ---------------------------------------------------------------------------

def test_parallel_explicit_judge_wins() -> None:
    explicit_judge = JudgeConfig(base_url=_URL, api_key="k", model="explicit-judge")
    cfg = _three_member_config(judge=explicit_judge)
    resolved = resolve_strategy_config(cfg)
    assert resolved.judge is not None
    assert resolved.judge.model == "explicit-judge"


# ---------------------------------------------------------------------------
# 3. gather_panel returns all 3 responses (all members propose)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_parallel_gather_uses_all_members_as_proposers(mock_router) -> None:
    mock_router.post(f"{_URL}/chat/completions").mock(
        return_value=httpx.Response(200, json=_completion("answer"))
    )
    cfg = _three_member_config()
    client = UpstreamClient()
    try:
        result = await gather_panel(
            {"messages": [{"role": "user", "content": "hi"}]},
            cfg,
            client,
        )
        assert len(result.responses) == 3
        assert not result.failures
    finally:
        await client.aclose()


# ---------------------------------------------------------------------------
# 4. Judge prompt contains all three panel answers
# ---------------------------------------------------------------------------

def test_parallel_judge_sees_all_three_answers() -> None:
    panel = PanelResult(
        responses=[
            MemberResponse(label="low", content="answer from low", model="m-low"),
            MemberResponse(label="mid", content="answer from mid", model="m-mid"),
            MemberResponse(label="high", content="answer from high", model="m-high"),
        ]
    )
    judge = JudgeConfig(base_url=_URL, api_key="k", model="judge")
    messages = build_judge_messages(
        [{"role": "user", "content": "question"}],
        panel,
        judge,
    )
    combined = " ".join(
        m["content"] for m in messages if isinstance(m.get("content"), str)
    )
    assert "answer from low" in combined
    assert "answer from mid" in combined
    assert "answer from high" in combined
    # Each answer preceded by its ### label block
    assert "### low" in combined
    assert "### mid" in combined
    assert "### high" in combined


# ---------------------------------------------------------------------------
# 5. Degradation: one member fails, gather_panel continues with 2
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_parallel_degrades_when_one_member_fails(mock_router) -> None:
    mock_router.post(f"{_URL}/chat/completions").mock(
        side_effect=[
            httpx.Response(200, json=_completion("good-1")),
            httpx.Response(500, json={"error": {"message": "boom"}}),
            httpx.Response(200, json=_completion("good-2")),
        ]
    )
    cfg = _three_member_config()
    client = UpstreamClient()
    try:
        result = await gather_panel(
            {"messages": [{"role": "user", "content": "hi"}]},
            cfg,
            client,
        )
        assert len(result.responses) == 2
        assert len(result.failures) == 1
    finally:
        await client.aclose()


# ---------------------------------------------------------------------------
# 6. Explicit tier fields: highest-tier member wins regardless of list order
# ---------------------------------------------------------------------------

def test_parallel_with_explicit_tiers() -> None:
    cfg = OpenFusionConfig(
        strategy=Strategy.PARALLEL,
        panel=[
            _member("m-t1", "t1", tier=1),
            _member("m-t3", "t3", tier=3),
            _member("m-t2", "t2", tier=2),
        ],
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=15),
    )
    resolved = resolve_strategy_config(cfg)
    assert resolved.judge is not None
    # tier=3 is the highest; that member is m-t3
    assert resolved.judge.model == "m-t3"


# ---------------------------------------------------------------------------
# 7. apply_overrides with strategy=parallel sets Strategy.PARALLEL
# ---------------------------------------------------------------------------

def test_override_strategy_parallel() -> None:
    base_cfg = OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[
            _member("base-model", "a"),
        ],
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=15),
    )
    result = apply_overrides(
        base_cfg,
        {"panel": ["override-m1", "override-m2"], "strategy": "parallel"},
    )
    assert result.strategy == Strategy.PARALLEL
    # Panel override was also applied
    assert len(result.panel) == 2
