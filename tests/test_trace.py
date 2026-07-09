"""Per-member latency recording and the structured fusion trace."""

from __future__ import annotations

import pytest
from conftest import FakeClient

from openfusion.config import (
    OpenFusionConfig,
    PanelMember,
    Strategy,
    TimeoutsConfig,
    TraceConfig,
)
from openfusion.panel import MemberFailure, MemberResponse, PanelResult, gather_panel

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


from openfusion.stream import build_trace_payload


def _panel_result() -> PanelResult:
    return PanelResult(
        responses=[
            MemberResponse(
                label="m-a",
                content="answer text from a",
                model="model-a",
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                elapsed_ms=120,
            ),
        ],
        failures=[
            MemberFailure(label="m-b", reason="boom", status_code=502, elapsed_ms=80),
        ],
    )


def test_trace_disabled_returns_none() -> None:
    config = _panel_config()  # trace.emit defaults to False
    assert build_trace_payload(_panel_result(), None, config) is None


def test_trace_payload_shape() -> None:
    config = _panel_config(trace=TraceConfig(emit=True))
    payload = build_trace_payload(
        _panel_result(),
        {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        config,
        selection={"winner": 0},
    )
    assert payload is not None
    assert payload["strategy"] == "panel"
    assert payload["counts"] == {"succeeded": 1, "failed": 1}
    (member,) = payload["members"]
    assert member["label"] == "m-a"
    assert member["ok"] is True
    assert member["elapsed_ms"] == 120
    assert "content" not in member  # include_content defaults to False
    (failure,) = payload["failures"]
    assert failure["reason"] == "boom"
    assert failure["status_code"] == 502
    assert payload["judge"]["usage"]["total_tokens"] == 150
    assert payload["selection"] == {"winner": 0}


def test_trace_include_content_truncates() -> None:
    config = _panel_config(
        trace=TraceConfig(emit=True, include_content=True, content_max_chars=6)
    )
    payload = build_trace_payload(_panel_result(), None, config)
    assert payload is not None
    assert payload["members"][0]["content"] == "answer"


from openfusion.stream import buffer_vote


@pytest.mark.asyncio
async def test_buffer_vote_attaches_fusion_trace() -> None:
    client = FakeClient()
    config = _panel_config(trace=TraceConfig(emit=True))
    response = await buffer_vote(dict(_BODY), config, client)
    trace = response["fusion_trace"]
    assert trace["counts"] == {"succeeded": 2, "failed": 0}
    assert trace["selection"]["members"] == 2
    assert {m["label"] for m in trace["members"]} == {"m-a", "m-b"}


@pytest.mark.asyncio
async def test_buffer_vote_omits_trace_by_default() -> None:
    client = FakeClient()
    response = await buffer_vote(dict(_BODY), _panel_config(), client)
    assert "fusion_trace" not in response
