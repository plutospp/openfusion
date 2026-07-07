"""Stream framing tests."""

from __future__ import annotations

import json

import httpx
import pytest

from openfusion.config import (
    Aggregator,
    AnalysisConfig,
    JudgeConfig,
    OpenFusionConfig,
    PanelMember,
    SelfFusionConfig,
    Strategy,
    TimeoutsConfig,
)
from openfusion.stream import ranked_and_stream, synthesize_and_stream, vote_and_stream
from openfusion.upstream import UpstreamClient


def _parse_sse(payload: str) -> list[tuple[str | None, str]]:
    events: list[tuple[str | None, str]] = []
    for block in payload.split("\n\n"):
        if not block.strip():
            continue
        event_name = None
        data = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[7:]
            elif line.startswith("data: "):
                data = line[6:]
        events.append((event_name, data))
    return events


@pytest.mark.asyncio
async def test_stream_emits_progress_and_done(mock_router) -> None:
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "a"}}]},
            ),
            httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "b"}}]},
            ),
            httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "c"}}]},
            ),
            httpx.Response(
                200,
                text=(
                    'data: {"choices":[{"delta":{"content":"final"},"finish_reason":null}]}\n\n'
                    'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                    "data: [DONE]\n\n"
                ),
                headers={"content-type": "text/event-stream"},
            ),
        ]
    )

    config = OpenFusionConfig(
        strategy=Strategy.SELF_FUSION,
        self_fusion=SelfFusionConfig(n=3),
        panel=[
            PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m", label="p"),
        ],
        judge=JudgeConfig(
            base_url="https://mock.upstream/v1",
            api_key="k",
            model="judge",
        ),
    )
    client = UpstreamClient()
    chunks: list[str] = []
    async for line in synthesize_and_stream(
        {"messages": [{"role": "user", "content": "hello"}]},
        config,
        client,
    ):
        chunks.append(line)

    events = _parse_sse("".join(chunks))
    assert any(event == "progress" for event, _ in events)
    assert events[-1][1] == "[DONE]"
    content_events = [data for event, data in events if event is None and data != "[DONE]"]
    assert any("final" in data for data in content_events)

    # Live per-member breakdown: one panel_member event per member, plus a
    # leading "panel" stage that names the models and the judge.
    progress = [json.loads(data) for event, data in events if event == "progress"]
    panel_stage = next(p for p in progress if p.get("stage") == "panel")
    assert panel_stage["total"] == 3 and len(panel_stage["models"]) == 3
    assert panel_stage["judge"] == "judge"
    member_events = [p for p in progress if p.get("stage") == "panel_member"]
    assert len(member_events) == 3
    assert member_events[-1]["completed"] == 3 and member_events[-1]["total"] == 3
    assert all(p["ok"] for p in member_events)
    await client.aclose()


@pytest.mark.asyncio
async def test_stream_emits_panel_answers_when_exposed(mock_router) -> None:
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(200, json={"choices": [{"message": {"content": "answer A"}}]}),
            httpx.Response(200, json={"choices": [{"message": {"content": "answer B"}}]}),
            httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"fused"},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n",
                headers={"content-type": "text/event-stream"},
            ),
        ]
    )
    config = OpenFusionConfig(
        strategy=Strategy.PANEL,
        expose_panel=True,
        panel=[
            PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m1", label="a"),
            PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m2", label="b"),
        ],
        judge=JudgeConfig(base_url="https://mock.upstream/v1", api_key="k", model="judge"),
    )
    client = UpstreamClient()
    chunks = [line async for line in synthesize_and_stream(
        {"messages": [{"role": "user", "content": "hi"}]}, config, client
    )]
    events = _parse_sse("".join(chunks))
    answers = [json.loads(data) for event, data in events if event == "panel_answer"]
    assert {a["model"] for a in answers} == {"m1", "m2"}
    assert {a["content"] for a in answers} == {"answer A", "answer B"}
    # The fused answer still streams as normal content.
    assert any("fused" in data for event, data in events if event is None)
    await client.aclose()


@pytest.mark.asyncio
async def test_synth_stream_emits_tool_call_delta_and_strips_tag(mock_router) -> None:
    """Regression: the judge streaming a <tool_call> JSON block must NOT leak the
    raw tag text. The streaming path should buffer judge output, extract
    tool_calls, and emit a single delta.tool_calls chunk with finish_reason
    "tool_calls" plus a terminal [DONE]."""

    judge_sse = (
        'data: {"choices":[{"delta":{"content":"sure, calling: "},'
        '"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{"content":'
        '"<tool_call>{\\"name\\":\\"lookup\\",\\"arguments\\":'
        '{\\"q\\":\\"x\\"}}</tool_call>"},'
        '"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        'data: [DONE]\n\n'
    )

    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "panel-a"}}]},
            ),
            httpx.Response(
                200,
                text=judge_sse,
                headers={"content-type": "text/event-stream"},
            ),
        ]
    )

    config = OpenFusionConfig(
        strategy=Strategy.SELF_FUSION,
        self_fusion=SelfFusionConfig(n=1),
        panel=[
            PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m", label="p"),
        ],
        judge=JudgeConfig(
            base_url="https://mock.upstream/v1",
            api_key="k",
            model="judge",
        ),
    )
    client = UpstreamClient()
    chunks: list[str] = []
    async for line in synthesize_and_stream(
        {"messages": [{"role": "user", "content": "call lookup"}]},
        config,
        client,
    ):
        chunks.append(line)

    events = _parse_sse("".join(chunks))
    # Exactly one terminal [DONE], never duplicated.
    done_events = [d for _, d in events if d == "[DONE]"]
    assert done_events == ["[DONE]"], f"expected single [DONE], got {done_events!r}"

    content_deltas = []
    tool_call_deltas = []
    for event_name, data in events:
        if event_name is not None or data == "[DONE]":
            continue
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            continue
        for choice in payload.get("choices", []):
            delta = choice.get("delta", {})
            if "tool_calls" in delta:
                tool_call_deltas.append(delta["tool_calls"])
            if "content" in delta and delta["content"] is not None:
                content_deltas.append(delta["content"])

    # The raw <tool_call> tag must NEVER appear in any content delta.
    joined_content = "".join(content_deltas)
    assert "<tool_call>" not in joined_content, (
        f"raw tool_call tag leaked into content: {joined_content!r}"
    )
    assert "</tool_call>" not in joined_content

    # We must have produced a structured tool_calls delta.
    assert tool_call_deltas, "no delta.tool_calls chunk was emitted"
    tc = tool_call_deltas[0][0]
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "lookup"
    assert json.loads(tc["function"]["arguments"]) == {"q": "x"}
    assert "id" in tc and tc["id"].startswith("call_")

    # The terminal chunk must carry finish_reason: tool_calls.
    last_data = json.loads(events[-2][1])  # events[-1] is [DONE]
    last_choice = last_data["choices"][0]
    assert last_choice.get("finish_reason") == "tool_calls", (
        f"terminal finish_reason was {last_choice.get('finish_reason')!r}"
    )

    await client.aclose()


@pytest.mark.asyncio
async def test_synth_stream_handles_trailing_tool_call_across_chunks(mock_router) -> None:
    """Regression: even when the </tool_call> tag straddles an SSE chunk
    boundary near the end of the judge output (i.e. the splitter withholds
    a sentinel-length tail), extraction must succeed. The path must call
    splitter.flush() BEFORE _extract_and_strip_tool_calls()."""

    import json as _json
    _delta1 = _json.dumps(
        {"choices": [{"delta": {"content": "calling: "}, "finish_reason": None}]}
    )
    # The second chunk is just long enough that the splitter withholds a
    # tail of length len(ANALYSIS_SENTINEL)-1 = 44 chars, and the closing
    # </tool_call> tag is fully inside that withheld tail.
    _tail_chunk = '<tool_call>{"name":"lookup","arguments":{"q":"trailing"}}</tool_call>'
    _delta2 = _json.dumps(
        {"choices": [{"delta": {"content": _tail_chunk}, "finish_reason": None}]}
    )
    _delta3 = _json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    judge_sse = (
        f"data: {_delta1}\n\n"
        f"data: {_delta2}\n\n"
        f"data: {_delta3}\n\n"
        "data: [DONE]\n\n"
    )

    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "panel-a"}}]},
            ),
            httpx.Response(
                200,
                text=judge_sse,
                headers={"content-type": "text/event-stream"},
            ),
        ]
    )

    config = OpenFusionConfig(
        strategy=Strategy.SELF_FUSION,
        self_fusion=SelfFusionConfig(n=1),
        panel=[
            PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m", label="p"),
        ],
        judge=JudgeConfig(
            base_url="https://mock.upstream/v1",
            api_key="k",
            model="judge",
        ),
        # Splitter must be active so flush() withholds a tail at end of
        # judge output; otherwise this test wouldn't exercise the
        # flush-before-extract ordering.
        analysis=AnalysisConfig(emit=True),
    )
    client = UpstreamClient()
    chunks: list[str] = []
    async for line in synthesize_and_stream(
        {"messages": [{"role": "user", "content": "call lookup"}]},
        config,
        client,
    ):
        chunks.append(line)

    events = _parse_sse("".join(chunks))
    tool_call_deltas: list[list[dict[str, Any]]] = []
    for event_name, data in events:
        if event_name is not None or data == "[DONE]":
            continue
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            continue
        for choice in payload.get("choices", []):
            delta = choice.get("delta", {})
            if "tool_calls" in delta:
                tool_call_deltas.append(delta["tool_calls"])

    assert tool_call_deltas, (
        "extraction failed for a tool_call that ended the judge output \u2014 "
        "splitter.flush() must run before _extract_and_strip_tool_calls()"
    )
    tc = tool_call_deltas[0][0]
    assert tc["function"]["name"] == "lookup"
    assert json.loads(tc["function"]["arguments"]) == {"q": "trailing"}
    await client.aclose()


def _panel_config(aggregator: Aggregator) -> OpenFusionConfig:
    return OpenFusionConfig(
        strategy=Strategy.PANEL,
        aggregator=aggregator,
        panel=[
            PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m1"),
            PanelMember(base_url="https://mock.upstream/v1", api_key="k", model="m2"),
        ],
        judge=JudgeConfig(base_url="https://mock.upstream/v1", api_key="k", model="judge"),
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=15),
    )


@pytest.mark.asyncio
async def test_vote_and_stream_sends_error_chunk_on_panel_failure(mock_router) -> None:
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        return_value=httpx.Response(500, json={"error": {"message": "upstream down"}})
    )
    config = _panel_config(Aggregator.VOTE)
    client = UpstreamClient()
    chunks = [line async for line in vote_and_stream(
        {"messages": [{"role": "user", "content": "hi"}]}, config, client
    )]
    await client.aclose()

    events = _parse_sse("".join(chunks))
    # Stream must end with [DONE] even on panel failure.
    assert events[-1][1] == "[DONE]"
    # There must be an error data chunk before [DONE].
    error_events = [
        json.loads(data)
        for event, data in events
        if event is None and data != "[DONE]"
        if "error" in json.loads(data)
    ]
    assert error_events, "expected an SSE error chunk"


@pytest.mark.asyncio
async def test_ranked_and_stream_sends_error_chunk_on_panel_failure(mock_router) -> None:
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        return_value=httpx.Response(500, json={"error": {"message": "upstream down"}})
    )
    config = _panel_config(Aggregator.RANKED)
    client = UpstreamClient()
    chunks = [line async for line in ranked_and_stream(
        {"messages": [{"role": "user", "content": "hi"}]}, config, client
    )]
    await client.aclose()

    events = _parse_sse("".join(chunks))
    assert events[-1][1] == "[DONE]"
    error_events = [
        json.loads(data)
        for event, data in events
        if event is None and data != "[DONE]"
        if "error" in json.loads(data)
    ]
    assert error_events, "expected an SSE error chunk"
