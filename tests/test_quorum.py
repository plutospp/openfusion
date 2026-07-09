"""Quorum + grace cancellation for the single-layer panel wave."""

from __future__ import annotations

import time

import pytest
from conftest import FakeClient

from openfusion.config import (
    OpenFusionConfig,
    PanelMember,
    QuorumConfig,
    Strategy,
    TimeoutsConfig,
)
from openfusion.panel import gather_panel

_BODY = {"messages": [{"role": "user", "content": "hello"}]}


def _member(name: str) -> PanelMember:
    return PanelMember(
        base_url="https://mock.upstream/v1", api_key="key", model=name, label=name
    )


def _config(*, min_members: int = 0, grace_seconds: float = 0.0) -> OpenFusionConfig:
    return OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[_member("fast-a"), _member("fast-b"), _member("slow-c")],
        quorum=QuorumConfig(min_members=min_members, grace_seconds=grace_seconds),
        timeouts=TimeoutsConfig(member_seconds=30, judge_seconds=30, total_seconds=60),
    )


@pytest.mark.asyncio
async def test_quorum_cancels_stragglers() -> None:
    client = FakeClient(delays={"slow-c": 30.0})
    config = _config(min_members=2, grace_seconds=0.1)
    started = time.monotonic()
    result = await gather_panel(dict(_BODY), config, client)
    elapsed = time.monotonic() - started
    assert elapsed < 5.0  # did not wait for the 30s member
    assert {r.label for r in result.responses} == {"fast-a", "fast-b"}
    assert len(result.failures) == 1
    assert result.failures[0].label == "slow-c"
    assert "quorum" in result.failures[0].reason


@pytest.mark.asyncio
async def test_quorum_disabled_waits_for_all() -> None:
    client = FakeClient(delays={"slow-c": 0.3})
    config = _config()  # min_members=0 -> disabled
    result = await gather_panel(dict(_BODY), config, client)
    assert len(result.responses) == 3
    assert result.failures == []


@pytest.mark.asyncio
async def test_grace_lets_near_finishers_complete() -> None:
    client = FakeClient(delays={"slow-c": 0.2})
    config = _config(min_members=2, grace_seconds=5.0)
    result = await gather_panel(dict(_BODY), config, client)
    assert len(result.responses) == 3  # slow-c finished within grace
    assert result.failures == []


@pytest.mark.asyncio
async def test_quorum_at_or_above_panel_size_is_ignored() -> None:
    client = FakeClient(delays={"slow-c": 0.2})
    config = _config(min_members=3, grace_seconds=0.0)
    result = await gather_panel(dict(_BODY), config, client)
    assert len(result.responses) == 3
