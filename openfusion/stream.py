"""OpenAI SSE framing and streaming orchestration."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from openfusion.config import OpenFusionConfig, Strategy
from openfusion.panel import PanelResult, expand_panel_members, gather_panel
from openfusion.ranked import pick_best
from openfusion.synthesize import ANALYSIS_SENTINEL, extract_tool_calls, synthesize
from openfusion.upstream import UpstreamClient
from openfusion.vote import majority_vote


def _sse_line(event: str | None, data: str) -> str:
    if event:
        return f"event: {event}\ndata: {data}\n\n"
    return f"data: {data}\n\n"


def _progress(payload: dict[str, Any]) -> str:
    return _sse_line("progress", json.dumps(payload))


async def capture_stream(
    lines: AsyncIterator[str],
    on_complete: Callable[[str, dict[str, Any] | None], Awaitable[None]],
) -> AsyncIterator[str]:
    """Pass SSE lines through while accumulating the answer text and final usage.

    Calls ``on_complete(content, usage)`` once the stream ends cleanly (used for
    response caching and usage metering). Skipped if an error chunk was seen.
    """
    parts: list[str] = []
    usage: dict[str, Any] | None = None
    errored = False
    async for line in lines:
        event: str | None = None
        data: str | None = None
        for raw in line.split("\n"):
            if raw.startswith("event:"):
                event = raw[6:].strip()
            elif raw.startswith("data:"):
                data = raw[5:].strip()
        if data and data != "[DONE]":
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict):
                if event == "usage":
                    usage = obj.get("total") or obj
                elif "error" in obj:
                    errored = True
                else:
                    delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                    text = delta.get("content")
                    if isinstance(text, str):
                        parts.append(text)
        yield line
    if not errored:
        await on_complete("".join(parts), usage)


def replay_cached_stream(
    content: str, usage: dict[str, Any] | None, model: str
) -> AsyncIterator[str]:
    """Serve a cached answer as an SSE stream (a single content chunk)."""
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    async def gen() -> AsyncIterator[str]:
        yield _sse_line(
            None,
            json.dumps(
                _chunk(
                    chunk_id=chunk_id,
                    created=created,
                    model=model,
                    delta={"role": "assistant", "content": content},
                    finish_reason=None,
                )
            ),
        )
        yield _sse_line(
            None,
            json.dumps(
                _chunk(
                    chunk_id=chunk_id, created=created, model=model, delta={}, finish_reason="stop"
                )
            ),
        )
        if usage:
            yield _sse_line("usage", json.dumps({"total": usage, "cached": True}))
        yield _sse_line(None, "[DONE]")

    return gen()


def cached_response_dict(content: str, usage: dict[str, Any] | None, model: str) -> dict[str, Any]:
    """Build a non-streaming chat completion from a cached answer."""
    response: dict[str, Any] = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "cached": True,
    }
    if usage:
        response["usage"] = usage
    return response


async def gather_with_progress(
    request_body: dict[str, Any],
    config: OpenFusionConfig,
    client: UpstreamClient,
    *,
    cancel_event: asyncio.Event | None = None,
) -> AsyncIterator[str | PanelResult]:
    """Run the panel, yielding progress SSE lines per member, then the PanelResult.

    Yields `event: progress` strings as members finish, and finally yields the
    `PanelResult` (the consumer should `isinstance`-check the last item).
    """
    members = expand_panel_members(config)
    panel_models = [member.model for member, _ in members]
    total = len(members)

    # For cascade, proposal callbacks and rung callbacks flow through the
    # same queue. Track them separately so `completed` never exceeds `total`
    # for either stage (FUSION-REVIEW 4.11 + plan §3.6).
    is_cascade = config.strategy == Strategy.CASCADE
    rung_total = max(0, total - 2) if is_cascade else 0
    rung_done = 0

    initial_message = f"Querying {total} model{'s' if total != 1 else ''}"
    if is_cascade and rung_total > 0:
        initial_message += f" + {rung_total} aggregation rung{'s' if rung_total != 1 else ''}"

    yield _progress(
        {
            "stage": "panel",
            "message": initial_message,
            "models": panel_models,
            "total": total,
            "judge": config.judge.model if config.judge else None,
        }
    )

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def on_member(
        label: str,
        model: str,
        ok: bool,
        content: str,
        *,
        stage: str = "panel_member",
    ) -> None:
        await queue.put(
            {"model": model, "label": label, "ok": ok, "content": content, "stage": stage}
        )

    task = asyncio.create_task(
        gather_panel(request_body, config, client, cancel_event=cancel_event, on_member=on_member)
    )
    done = 0
    while not task.done() or not queue.empty():
        try:
            item = await asyncio.wait_for(queue.get(), timeout=0.2)
        except TimeoutError:
            continue
        stage = item.get("stage", "panel_member")
        if stage == "cascade_rung":
            rung_done += 1
            yield _progress(
                {
                    "stage": "cascade_rung",
                    "aggregator": item["model"],
                    "ok": item["ok"],
                    "completed": rung_done,
                    "total": rung_total,
                }
            )
            continue
        # Proposal callback (panel_member stage).
        done += 1
        if config.expose_panel and item["ok"]:
            yield _sse_line(
                "panel_answer",
                json.dumps(
                    {"model": item["model"], "label": item["label"], "content": item["content"]}
                ),
            )
        yield _progress(
            {
                "stage": "panel_member",
                "model": item["model"],
                "ok": item["ok"],
                "completed": done,
                "total": total,
            }
        )
    yield await task


class _AnalysisSplitter:
    """Split a judge stream into the answer and a trailing analysis block.

    Everything before ``ANALYSIS_SENTINEL`` is the answer (streamed as content);
    everything after is collected as the structured analysis. A short tail is
    held back so a sentinel straddling two chunks is still detected.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._past_sentinel = False
        self.analysis = ""

    def feed(self, delta: str) -> str:
        if self._past_sentinel:
            self.analysis += delta
            return ""
        self._buffer += delta
        index = self._buffer.find(ANALYSIS_SENTINEL)
        if index != -1:
            answer = self._buffer[:index]
            self.analysis += self._buffer[index + len(ANALYSIS_SENTINEL) :]
            self._buffer = ""
            self._past_sentinel = True
            return answer
        safe = len(self._buffer) - (len(ANALYSIS_SENTINEL) - 1)
        if safe <= 0:
            return ""
        out = self._buffer[:safe]
        self._buffer = self._buffer[safe:]
        return out

    def flush(self) -> str:
        if self._past_sentinel:
            return ""
        out = self._buffer
        self._buffer = ""
        return out

    def analysis_payload(self) -> dict[str, Any] | None:
        text = self.analysis.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {"raw": text}
        return parsed if isinstance(parsed, dict) else {"raw": text}


def _chunk(
    *,
    chunk_id: str,
    created: int,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
) -> dict[str, Any]:
    choice: dict[str, Any] = {"index": 0, "delta": delta}
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason
    else:
        choice["finish_reason"] = None
    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [choice],
    }


async def synthesize_and_stream(
    request_body: dict[str, Any],
    config: OpenFusionConfig,
    client: UpstreamClient,
    *,
    cancel_event: asyncio.Event | None = None,
) -> AsyncIterator[str]:
    """Gather the panel, synthesize with the judge, and emit OpenAI-compatible SSE."""
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    model = config.fusion_model_name

    panel: PanelResult | None = None
    try:
        async for item in gather_with_progress(
            request_body, config, client, cancel_event=cancel_event
        ):
            if isinstance(item, PanelResult):
                panel = item
            else:
                yield item
    except Exception as exc:  # noqa: BLE001 - panel failed; report and end the stream
        yield _sse_line(
            None,
            json.dumps(
                {"error": {"message": str(exc), "type": "upstream_error", "code": "panel_error"}}
            ),
        )
        yield _sse_line(None, "[DONE]")
        return
    assert panel is not None

    yield _progress(
        {
            "stage": "synthesis",
            "message": f"Synthesizing with {config.judge.model if config.judge else 'judge'}",
            "panel_count": len(panel.responses),
            "failed_count": len(panel.failures),
        }
    )

    role_sent = False
    finish_reason: str | None = None
    judge_usage: dict[str, float] | None = None
    splitter = _AnalysisSplitter() if config.analysis.emit else None

    def _content_chunk(text: str, reason: str | None) -> str:
        nonlocal role_sent
        chunk_delta: dict[str, Any] = {}
        if not role_sent:
            chunk_delta["role"] = "assistant"
            role_sent = True
        if text:
            chunk_delta["content"] = text
        return _sse_line(
            None,
            json.dumps(
                _chunk(
                    chunk_id=chunk_id,
                    created=created,
                    model=model,
                    delta=chunk_delta,
                    finish_reason=reason,
                )
            ),
        )

    def _tool_calls_chunk(tool_calls: list[dict[str, Any]]) -> str:
        nonlocal role_sent
        chunk_delta: dict[str, Any] = {"tool_calls": tool_calls}
        if not role_sent:
            chunk_delta["role"] = "assistant"
            role_sent = True
        # NOTE: keep finish_reason None here. OpenAI-compatible clients (e.g.
        # omp) may stop accumulating tool_calls as soon as they see a
        # non-null finish_reason on the same chunk. The terminal chunk below
        # (with delta={}, finish_reason="tool_calls") is the one that
        # signals the end of the stream.
        return _sse_line(
            None,
            json.dumps(
                _chunk(
                    chunk_id=chunk_id,
                    created=created,
                    model=model,
                    delta=chunk_delta,
                    finish_reason=None,
                )
            ),
        )

    # Buffer the judge stream so <tool_call> JSON is not leaked as plain text to
    # the client. We must post-process the *complete* judge output to extract
    # <tool_call> blocks and emit them as OpenAI `delta.tool_calls` chunks with
    # the right index/id/type/function shape — otherwise OpenAI-compatible
    # clients (incl. omp -p) will treat the tag text as content and never
    # execute the tool. Token-level streaming is sacrificed for tool-calling
    # correctness.
    buffered: list[str] = []
    try:
        async for delta, usage, reason in synthesize(
            request_body,
            panel,
            config,
            client,
            timeout=config.timeouts.judge_seconds,
        ):
            if reason:
                finish_reason = reason
            if usage:
                judge_usage = usage
            if delta:
                if splitter:
                    # Append whatever the splitter emits as the answer text so
                    # tool-call extraction sees the full judge output. Drop
                    # any post-sentinel text (collected into splitter.analysis
                    # via feed()).
                    chunk = splitter.feed(delta)
                    if chunk:
                        buffered.append(chunk)
                else:
                    buffered.append(delta)
    except Exception as exc:  # noqa: BLE001 - stream error chunk after 200
        error_payload = {
            "error": {
                "message": str(exc),
                "type": "upstream_error",
                "code": "judge_stream_error",
            }
        }
        yield _sse_line(None, json.dumps(error_payload))
        yield _sse_line(None, "[DONE]")
        return

    # IMPORTANT: when the splitter is active, flush() releases the trailing
    # sentinel-length tail (up to len(ANALYSIS_SENTINEL)-1 chars) that feed()
    # held back so the sentinel could be detected across chunk boundaries.
    # Without this, a </tool_call> tag at the very end of the judge output can
    # be truncated and tool_call extraction fails.
    if splitter:
        tail = splitter.flush()
        if tail:
            buffered.append(tail)

    raw_content = "".join(buffered)
    clean_content, extracted_tcs = _extract_and_strip_tool_calls(raw_content)

    if extracted_tcs:
        # Re-key tool_calls with sequential index values (OpenAI's streaming
        # schema requires index 0..N-1).
        tool_call_chunks: list[dict[str, Any]] = []
        for i, tc in enumerate(extracted_tcs):
            tc_index = tc.get("index", i)
            tool_call_chunks.append(
                {
                    "index": tc_index,
                    "id": tc.get("id", f"call_{uuid.uuid4().hex[:24]}"),
                    "type": "function",
                    "function": {
                        "name": tc.get("function", {}).get("name", ""),
                        "arguments": tc.get("function", {}).get("arguments", "{}"),
                    },
                }
            )
        yield _tool_calls_chunk(tool_call_chunks)
        # IMPORTANT: do NOT ship the judge's preamble ("I'll read the file…")
        # as a content delta. Clients (incl. omp -p) treat the first turn's
        # text as the final assistant answer and never reach the post-tool
        # synthesis turn. The proper user-visible response comes from the
        # FOLLOW-UP assistant turn after the tool result is appended to the
        # conversation.
        finish_reason = "tool_calls"
    else:
        if clean_content:
            yield _content_chunk(clean_content, None)
        if not finish_reason:
            finish_reason = "stop"

    terminal = _chunk(
        chunk_id=chunk_id,
        created=created,
        model=model,
        delta={},
        finish_reason=finish_reason or "stop",
    )
    yield _sse_line(None, json.dumps(terminal))

    if splitter:
        analysis = splitter.analysis_payload()
        if analysis:
            yield _sse_line("analysis", json.dumps(analysis))

    trace = build_trace_payload(panel, judge_usage, config)
    if trace:
        yield _sse_line("trace", json.dumps(trace))

    usage_payload = _build_usage_payload(panel, judge_usage)
    if usage_payload:
        yield _sse_line("usage", json.dumps(usage_payload))

    yield _sse_line(None, "[DONE]")


def _build_usage_payload(
    panel: PanelResult,
    judge_usage: dict[str, float] | None,
) -> dict[str, Any] | None:
    panel_usage = panel.usage_total
    if panel_usage is None and judge_usage is None:
        return None

    payload: dict[str, Any] = {
        "panel": [
            {"label": response.label, "usage": response.usage}
            for response in panel.responses
            if response.usage
        ],
        "panel_total": panel_usage,
        "judge": judge_usage,
    }
    if panel_usage and judge_usage:
        total = {
            "prompt_tokens": panel_usage.get("prompt_tokens", 0)
            + judge_usage.get("prompt_tokens", 0),
            "completion_tokens": panel_usage.get("completion_tokens", 0)
            + judge_usage.get("completion_tokens", 0),
            "total_tokens": panel_usage.get("total_tokens", 0) + judge_usage.get("total_tokens", 0),
        }
        if "cost" in panel_usage or "cost" in judge_usage:
            total["cost"] = panel_usage.get("cost", 0.0) + judge_usage.get("cost", 0.0)
        payload["total"] = total
    return payload


def build_trace_payload(
    panel: PanelResult,
    judge_usage: dict[str, float] | None,
    config: OpenFusionConfig,
    *,
    selection: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Structured fusion trace: who ran, what happened, what it cost.

    Returns None unless config.trace.emit is set. `selection` carries the
    vote/ranked winner metadata when those aggregators are in play.
    """
    if not config.trace.emit:
        return None
    members: list[dict[str, Any]] = []
    for response in panel.responses:
        row: dict[str, Any] = {
            "label": response.label,
            "model": response.model,
            "ok": True,
            "chars": len(response.content),
            "elapsed_ms": response.elapsed_ms,
            "usage": response.usage,
        }
        if config.trace.include_content:
            row["content"] = response.content[: config.trace.content_max_chars]
        members.append(row)
    failures = [
        {
            "label": failure.label,
            "ok": False,
            "reason": failure.reason,
            "status_code": failure.status_code,
            "elapsed_ms": failure.elapsed_ms,
        }
        for failure in panel.failures
    ]
    payload: dict[str, Any] = {
        "strategy": config.strategy.value,
        "aggregator": config.aggregator.value,
        "members": members,
        "failures": failures,
        "counts": {"succeeded": len(members), "failed": len(failures)},
        "judge": {
            "model": config.judge.model if config.judge else None,
            "usage": judge_usage,
        },
    }
    if selection is not None:
        payload["selection"] = selection
    return payload


async def vote_and_stream(
    request_body: dict[str, Any],
    config: OpenFusionConfig,
    client: UpstreamClient,
    *,
    cancel_event: asyncio.Event | None = None,
) -> AsyncIterator[str]:
    """Gather the panel, majority-vote, and emit the winning answer as SSE."""
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    model = config.fusion_model_name

    panel: PanelResult | None = None
    try:
        async for item in gather_with_progress(
            request_body, config, client, cancel_event=cancel_event
        ):
            if isinstance(item, PanelResult):
                panel = item
            else:
                yield item
    except Exception as exc:  # noqa: BLE001 - panel failed; report and end the stream
        yield _sse_line(
            None,
            json.dumps(
                {"error": {"message": str(exc), "type": "upstream_error", "code": "panel_error"}}
            ),
        )
        yield _sse_line(None, "[DONE]")
        return
    assert panel is not None
    content, vote_meta = majority_vote(panel)

    yield _sse_line(
        "progress",
        json.dumps(
            {
                "stage": "vote",
                "message": "Majority vote over panel answers",
                "panel_count": len(panel.responses),
                "failed_count": len(panel.failures),
                "agreement": vote_meta.get("agreement"),
            }
        ),
    )

    yield _sse_line(
        None,
        json.dumps(
            _chunk(
                chunk_id=chunk_id,
                created=created,
                model=model,
                delta={"role": "assistant", "content": content},
                finish_reason=None,
            )
        ),
    )
    yield _sse_line(
        None,
        json.dumps(
            _chunk(chunk_id=chunk_id, created=created, model=model, delta={}, finish_reason="stop")
        ),
    )

    trace = build_trace_payload(panel, None, config, selection=vote_meta)
    if trace:
        yield _sse_line("trace", json.dumps(trace))

    usage_payload = _build_usage_payload(panel, None)
    if usage_payload:
        yield _sse_line("usage", json.dumps(usage_payload))

    yield _sse_line(None, "[DONE]")


async def buffer_vote(
    request_body: dict[str, Any],
    config: OpenFusionConfig,
    client: UpstreamClient,
) -> dict[str, Any]:
    """Non-streaming majority vote over the panel."""
    panel = await gather_panel(request_body, config, client)
    content, vote_meta = majority_vote(panel)

    response: dict[str, Any] = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": config.fusion_model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }
    panel_usage = panel.usage_total
    if panel_usage:
        response["usage"] = panel_usage
    trace = build_trace_payload(panel, None, config, selection=vote_meta)
    if trace:
        response["fusion_trace"] = trace
    return response


def _extract_and_strip_tool_calls(content: str) -> tuple[str, list[dict[str, Any]] | None]:
    """Extract <tool_call> JSON from judge output; return (clean_content, tool_calls)."""
    tc = extract_tool_calls(content)
    if tc:
        import re
        clean = re.sub(r'<tool_call>.*?</tool_call>\s*', '', content, flags=re.DOTALL).strip()
        return clean, tc
    return content, None


async def buffer_synthesis(
    request_body: dict[str, Any],
    config: OpenFusionConfig,
    client: UpstreamClient,
) -> dict[str, Any]:
    """Non-streaming synthesis by buffering judge output."""
    content_parts: list[str] = []
    finish_reason = "stop"
    judge_usage: dict[str, float] | None = None
    splitter = _AnalysisSplitter() if config.analysis.emit else None

    panel = await gather_panel(request_body, config, client)
    async for delta, usage, reason in synthesize(
        request_body,
        panel,
        config,
        client,
        timeout=config.timeouts.judge_seconds,
    ):
        if delta:
            content_parts.append(splitter.feed(delta) if splitter else delta)
        if reason:
            finish_reason = reason
        if usage:
            judge_usage = usage
    if splitter:
        content_parts.append(splitter.flush())

    usage_payload = _build_usage_payload(panel, judge_usage)
    raw_content = "".join(content_parts)
    clean_content, tool_calls = _extract_and_strip_tool_calls(raw_content)
    message: dict[str, Any] = {"role": "assistant", "content": clean_content}
    if tool_calls:
        message["tool_calls"] = tool_calls
        finish_reason = "tool_calls"
    response: dict[str, Any] = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": config.fusion_model_name,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
    }
    if splitter:
        analysis = splitter.analysis_payload()
        if analysis:
            response["analysis"] = analysis
    if usage_payload and usage_payload.get("total"):
        response["usage"] = usage_payload["total"]
    trace = build_trace_payload(panel, judge_usage, config)
    if trace:
        response["fusion_trace"] = trace
    return response


async def ranked_and_stream(
    request_body: dict[str, Any],
    config: OpenFusionConfig,
    client: UpstreamClient,
    *,
    cancel_event: asyncio.Event | None = None,
) -> AsyncIterator[str]:
    """Gather the panel, have the judge pick the best answer, and stream it."""
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    model = config.fusion_model_name

    panel: PanelResult | None = None
    try:
        async for item in gather_with_progress(
            request_body, config, client, cancel_event=cancel_event
        ):
            if isinstance(item, PanelResult):
                panel = item
            else:
                yield item
    except Exception as exc:  # noqa: BLE001 - panel failed; report and end the stream
        yield _sse_line(
            None,
            json.dumps(
                {"error": {"message": str(exc), "type": "upstream_error", "code": "panel_error"}}
            ),
        )
        yield _sse_line(None, "[DONE]")
        return
    assert panel is not None
    content, meta = await pick_best(
        request_body, panel, config, client, timeout=config.timeouts.judge_seconds
    )

    yield _sse_line(
        "progress",
        json.dumps(
            {
                "stage": "ranked",
                "message": "Selecting the best panel answer",
                "panel_count": len(panel.responses),
                "winner": meta.get("winner"),
            }
        ),
    )
    yield _sse_line(
        None,
        json.dumps(
            _chunk(
                chunk_id=chunk_id,
                created=created,
                model=model,
                delta={"role": "assistant", "content": content},
                finish_reason=None,
            )
        ),
    )
    yield _sse_line(
        None,
        json.dumps(
            _chunk(chunk_id=chunk_id, created=created, model=model, delta={}, finish_reason="stop")
        ),
    )
    trace = build_trace_payload(panel, None, config, selection=meta)
    if trace:
        yield _sse_line("trace", json.dumps(trace))

    usage_payload = _build_usage_payload(panel, None)
    if usage_payload:
        yield _sse_line("usage", json.dumps(usage_payload))
    yield _sse_line(None, "[DONE]")


async def buffer_ranked(
    request_body: dict[str, Any],
    config: OpenFusionConfig,
    client: UpstreamClient,
) -> dict[str, Any]:
    """Non-streaming ranked-choice selection."""
    panel = await gather_panel(request_body, config, client)
    content, meta = await pick_best(
        request_body, panel, config, client, timeout=config.timeouts.judge_seconds
    )
    response: dict[str, Any] = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": config.fusion_model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }
    panel_usage = panel.usage_total
    if panel_usage:
        response["usage"] = panel_usage
    trace = build_trace_payload(panel, None, config, selection=meta)
    if trace:
        response["fusion_trace"] = trace
    return response
