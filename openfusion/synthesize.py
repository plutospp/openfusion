"""Judge synthesis — yields text deltas only."""

from __future__ import annotations

import asyncio
import copy
import json
import re
import uuid
from typing import Any

from openfusion.codex import (
    codex_headers,
    codex_responses_url,
    get_codex_account_id,
    strip_codex_output_caps,
)
from openfusion.config import JudgeConfig, JudgeTransport, OpenFusionConfig
from openfusion.cost import CostPolicy, RequestPhase
from openfusion.errors import UpstreamError
from openfusion.panel import PanelResult
from openfusion.prompt_builder import extract_system_instructions, render_transcript
from openfusion.tools import apply_web_tools
from openfusion.upstream import UpstreamClient, extract_response_usage

JUDGE_SYSTEM_PROMPT = (
    "You are the synthesizer. Below are N independent answers to the same user request. "
    "Identify points of consensus, contradictions, partial coverage, unique insights, and "
    "blind spots. Then write a single best answer grounded in that analysis. "
    "Be concise and focused: lead with the answer, keep only the most important points, and cut "
    "redundancy, hedging, and filler. Prefer the shortest response that fully answers, and match "
    "length to the question — do not pad. Use headings or lists only when they aid clarity. "
    "Honor the original user's output format and constraints exactly. "
    "Do not mention the panel or that multiple answers existed. "
    "If any panel member proposed a tool call, select the single most appropriate one and output "
    "it wrapped in <tool_call> tags, e.g. <tool_call>{\"name\":\"tool_name\",\"arguments\":{...}}</tool_call>. "
    "Ensure the JSON inside <tool_call> is valid and the arguments exactly match the tool's schema. "
    "If no tool call is needed, do not output <tool_call> tags."
)

ANALYSIS_SENTINEL = "===ANALYSIS==="

ANALYSIS_INSTRUCTION = (
    "\n\nAfter the answer, output a line containing exactly "
    f"{ANALYSIS_SENTINEL} and then a single JSON object with keys: consensus, "
    "contradictions, partial_coverage, unique_insights, blind_spots. Each value is "
    "a short string or list of strings. Output nothing after the JSON."
)


def extract_tool_calls(text: str) -> list[dict[str, Any]] | None:
    """Extract <tool_call> JSON from judge output and format as OpenAI tool_calls."""
    matches = re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', text, flags=re.DOTALL)
    if not matches:
        return None
    tool_calls: list[dict[str, Any]] = []
    for i, raw_json in enumerate(matches):
        try:
            parsed = json.loads(raw_json.strip())
            tool_calls.append({
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": parsed.get("name", ""),
                    "arguments": json.dumps(parsed.get("arguments", {})),
                },
            })
        except (json.JSONDecodeError, AttributeError):
            continue
    return tool_calls if tool_calls else None



def _estimate_tokens(text: str) -> int:
    # Rough heuristic until tokenizer integration is added.
    return max(1, len(text) // 4)


def _truncate_panel_responses(
    responses: list[tuple[str, str]],
    max_tokens: int,
) -> list[tuple[str, str]]:
    """Truncate longest answers first until the injected panel fits the budget."""
    remaining = list(responses)
    while remaining:
        total = sum(_estimate_tokens(content) for _, content in remaining)
        if total <= max_tokens:
            return remaining
        longest_index = max(range(len(remaining)), key=lambda idx: len(remaining[idx][1]))
        label, content = remaining[longest_index]
        if len(content) <= 200:
            break
        truncated = content[: max(200, len(content) // 2)] + "\n...[truncated]"
        remaining[longest_index] = (label, truncated)
    return remaining


def _format_tool_schemas(tools):
    """Render the client tool schemas as a short JSON block for the judge prompt.
    The judge needs the function names + argument schemas to ground its
    <tool_call> output (we strip the native `tools` field from judge_body
    to force the XML path, so the schemas must be in the prompt instead)."""
    if not tools:
        return ""
    rendered = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            rendered.append({
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {}),
            })
        else:
            rendered.append(tool)
    if not rendered:
        return ""
    return (
        "Available tool schemas (use these for <tool_call> arguments):\n"
        f"```json\n{json.dumps(rendered, indent=2)}\n```"
    )


def build_judge_messages(
    original_messages: list[dict[str, Any]],
    panel: PanelResult,
    judge: JudgeConfig,
    client_tools: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    labeled_blocks = [(response.label, response.content) for response in panel.responses]
    capped = _truncate_panel_responses(labeled_blocks, judge.max_panel_tokens)
    panel_text = "\n\n".join(f"### {label}\n{content}" for label, content in capped)

    transcript = render_transcript(original_messages)
    system_text = extract_system_instructions(original_messages)

    tool_block = _format_tool_schemas(client_tools)

    judge_user_prompt = f"Original conversation:\n{transcript}"
    if system_text:
        judge_user_prompt += (
            "\n\n### Original system instructions (must be honored)\n" + system_text
        )
    judge_user_prompt += f"\n\nPanel answers:\n{panel_text}"
    if tool_block:
        judge_user_prompt += "\n\n" + tool_block

    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": judge_user_prompt},
    ]


def _extract_delta_content(chunk: dict[str, Any]) -> str:
    choices = chunk.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    return content if isinstance(content, str) else ""


def _extract_finish_reason(chunk: dict[str, Any]) -> str | None:
    choices = chunk.get("choices") or []
    if not choices:
        return None
    reason = choices[0].get("finish_reason")
    return reason if isinstance(reason, str) else None


async def synthesize(
    request_body: dict[str, Any],
    panel: PanelResult,
    config: OpenFusionConfig,
    client: UpstreamClient,
    *,
    timeout: float | None = None,
) -> AsyncIterator[tuple[str, dict[str, Any] | None, str | None]]:
    """Yield (text_delta, usage, finish_reason) tuples from the judge upstream."""
    judge = config.judge
    if judge is None:
        raise UpstreamError("Judge is not configured")

    messages = request_body.get("messages")
    if not isinstance(messages, list):
        raise UpstreamError("Request messages must be a list")

    judge_member = judge.as_member()
    judge_body = copy.deepcopy(request_body)
    judge_messages = build_judge_messages(messages, panel, judge, request_body.get("tools"))
    if config.analysis.emit and judge_messages:
        judge_messages[0]["content"] += ANALYSIS_INSTRUCTION
    judge_body["messages"] = judge_messages

    if judge.transport == JudgeTransport.OPENAI_CODEX_RESPONSES:
        account_id = get_codex_account_id(judge.api_key)
        url = codex_responses_url(judge.base_url)
        headers = codex_headers(judge.api_key, account_id)

        codex_body = {
            "model": judge.model,
            "instructions": JUDGE_SYSTEM_PROMPT,
            "input": [
                {"role": "user", "content": build_judge_messages(messages, panel, judge, request_body.get("tools"))[1]["content"]},
            ],
            "stream": True,
        }
        if config.analysis.emit:
            codex_body["instructions"] += ANALYSIS_INSTRUCTION
        codex_body = strip_codex_output_caps(codex_body)


        stream = await client.codex_responses(
            url,
            headers,
            codex_body,
            timeout=timeout,
            label="judge",
            phase=RequestPhase.JUDGE,
        )
        async for chunk in stream:
            event_type = str(chunk.get("type") or "").strip()
            if event_type in {"response.output_text.delta", "response.refusal.delta"}:
                delta = str(chunk.get("delta") or chunk.get("text") or "")
                finish_reason = chunk.get("finish_reason")
                if delta:
                    yield delta, extract_response_usage(chunk), finish_reason if isinstance(finish_reason, str) else None
                    continue
            if event_type in {"response.completed", "response.done", "response.incomplete"}:
                yield "", extract_response_usage(chunk), "stop"
                continue
            usage = extract_response_usage(chunk)
            if usage:
                yield "", usage, None
        return



    judge_body.pop("model", None)
    # Strip tools/tool_choice from the judge body. The streaming layer
    # (_extract_and_strip_tool_calls in stream.py) only recognizes the
    # <tool_call> XML path; if the judge emits native delta.tool_calls
    # chunks, _extract_delta_content() returns the text content only
    # and the tool call is lost. Forcing the XML path guarantees the
    # judge writes its tool call as text that we can re-emit as a
    # proper delta.tool_calls delta.
    judge_body.pop("tools", None)
    judge_body.pop("tool_choice", None)
    judge_body["stream"] = True
    if request_body.get("stream_options"):
        judge_body["stream_options"] = request_body["stream_options"]
    # Defensive: when both `max_tokens` and `max_completion_tokens` are
    # present, some upstreams (e.g. deepseek-v4) reject the request.
    # Prefer the newer `max_completion_tokens` and drop the legacy one.
    # Also strip `store` (rejected by Mistral strict validators).
    if "max_completion_tokens" in judge_body:
        judge_body.pop("max_tokens", None)
    judge_body.pop("store", None)
    judge_body = CostPolicy(config.cost_controls).apply_token_limit(
        judge_body,
        RequestPhase.JUDGE,
        reject_over_limit=True,
    )
    if config.tools.apply_to_judge:
        judge_body = apply_web_tools(judge_body, config.tools)

    # Retry on transient 429 — the judge can share a rate-limited endpoint with a
    # panel member (e.g. both on Z.AI); panel members already retry, so should the judge.
    max_attempts = 4
    for attempt in range(max_attempts):
        stream = await client.chat_completion(
            judge_member,
            judge_body,
            stream=True,
            timeout=timeout,
            phase=RequestPhase.JUDGE,
        )
        if not hasattr(stream, "__aiter__"):
            raise UpstreamError("Expected streaming judge response")
        try:
            async for chunk in stream:
                delta = _extract_delta_content(chunk)
                usage = extract_response_usage(chunk)
                finish_reason = _extract_finish_reason(chunk)
                if delta:
                    yield delta, usage, finish_reason
                elif usage or finish_reason:
                    yield "", usage, finish_reason
            return
        except UpstreamError as exc:
            if exc.upstream_status_code == 429 and attempt < max_attempts - 1:
                await asyncio.sleep(min(2 ** (attempt + 1), 8.0))
                continue
            raise
