"""Per-member latency recording and the structured fusion trace."""

from __future__ import annotations

import pytest
from conftest import FakeClient

from openfusion.config import OpenFusionConfig, PanelMember, Strategy, TimeoutsConfig
from openfusion.panel import gather_panel

_BODY = {"messages": [{"role": "user", "content": "hello"}]}


def _member(name: str) -> PanelMember:
    return PanelMember(
        base_url="https://mock.upstream/v1", api_key="key", model=name, label=name
    )


def _panel_config(**updates) -> OpenFusionConfig:
    return OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[_member("m-a"), _member("m-b")],
        timeouts=TimeoutsConfig(member_seconds=30, judge_seconds=30, total_seconds=60),
        **updates,
    )


@pytest.mark.asyncio
async def test_member_elapsed_ms_recorded() -> None:
    client = FakeClient(delays={"m-a": 0.05})
    result = await gather_panel(dict(_BODY), _panel_config(), client)
    assert len(result.responses) == 2
    for response in result.responses:
        assert response.elapsed_ms is not None
        assert response.elapsed_ms >= 0
