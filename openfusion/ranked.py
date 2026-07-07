"""Ranked-choice aggregation: the judge picks the single best answer.

A cheaper middle ground between majority vote and full synthesis. One short judge
call selects the strongest panel answer, which is returned verbatim — no long
synthesis generation, so it costs a fraction of the judge aggregator while still
using a model's judgment (unlike string-matching vote).
"""

from __future__ import annotations

import asyncio
import copy
import logging
import re
from typing import Any

from openfusion.config import OpenFusionConfig
from openfusion.cost import RequestPhase
from openfusion.errors import UpstreamError
from openfusion.panel import PanelResult
from openfusion.prompt_builder import extract_system_instructions, render_transcript
from openfusion.synthesize import _truncate_panel_responses
from openfusion.upstream import UpstreamClient, sanitize_upstream_body

logger = logging.getLogger(__name__)

_RANK_PROMPT = (
    "You are judging candidate answers to the same request. Reply with ONLY the "
    "number of the single best answer (most correct, complete, and useful). "
    "Output just the number, nothing else."
)


def build_ranking_messages(
    original_messages: list[dict[str, Any]],
    panel: PanelResult,
    max_panel_tokens: int = 120_000,
) -> list[dict[str, Any]]:
    # Cap the injected candidate answers so N long panel responses can't blow the
    # judge's context (mirrors synthesize.build_judge_messages). Longest first.
    labeled = [(str(i + 1), r.content) for i, r in enumerate(panel.responses)]
    capped = _truncate_panel_responses(labeled, max_panel_tokens)
    blocks = "\n\n".join(f"[{label}] {content}" for label, content in capped)
    transcript = render_transcript(original_messages)
    system_text = extract_system_instructions(original_messages)

    prompt = f"{_RANK_PROMPT}\n\nRequest:\n{transcript}"
    if system_text:
        prompt += "\n\n### Original system instructions (must be honored)\n" + system_text
    prompt += f"\n\nCandidate answers:\n{blocks}"

    return [{"role": "system", "content": _RANK_PROMPT}, {"role": "user", "content": prompt}]


def _parse_choice(text: str, n: int) -> int:
    """Return a 0-based index from the judge's reply; default to 0 on garbage."""
    match = re.search(r"\d+", text or "")
    if not match:
        logger.warning(
            "ranked judge returned unparseable reply %r; defaulting to first answer", text
        )
        return 0
    choice = int(match.group()) - 1
    if 0 <= choice < n:
        return choice
    logger.warning(
        "ranked judge reply %r is out of range [1, %d]; defaulting to first answer",
        text,
        n,
    )
    return 0


async def pick_best(
    request_body: dict[str, Any],
    panel: PanelResult,
    config: OpenFusionConfig,
    client: UpstreamClient,
    *,
    timeout: float | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return (best_answer_text, metadata) using one judge ranking call."""
    judge = config.judge
    if judge is None:
        raise UpstreamError("Ranked-choice aggregation requires a judge")
    responses = panel.responses
    if len(responses) == 1:
        return responses[0].content, {"winner": 0, "members": 1}

    messages = request_body.get("messages")
    if not isinstance(messages, list):
        raise UpstreamError("Request messages must be a list")

    judge_member = judge.as_member(label="ranker")
    body = copy.deepcopy(request_body)
    body["messages"] = build_ranking_messages(messages, panel, judge.max_panel_tokens)
    body.pop("model", None)
    for tool_key in ("tools", "tool_choice", "functions", "function_call"):
        body.pop(tool_key, None)
    # 64 tokens is sufficient for a single-digit rank; avoids starving reasoning
    # models that exhaust an 8-token budget on chain-of-thought and return empty
    # content. Use max_completion_tokens for broad provider compatibility;
    # sanitize_upstream_body will drop legacy max_tokens if both are present.
    body["max_completion_tokens"] = 64
    body["stream"] = False
    body = sanitize_upstream_body(body, streaming=False)

    # 429 retry with capped backoff (3 attempts). The ranking judge can share a
    # rate-limited endpoint with a panel member; mirrors panel._call_member pattern.
    payload: dict[str, Any] | None = None
    for attempt in range(3):
        try:
            result = await client.chat_completion(
                judge_member, body, stream=False, timeout=timeout, phase=RequestPhase.JUDGE
            )
            if not isinstance(result, dict):
                raise UpstreamError("Expected JSON ranking response")
            payload = result
            break
        except UpstreamError as exc:
            if exc.upstream_status_code == 429 and attempt < 2:
                await asyncio.sleep(min(2 ** (attempt + 1), 8.0))
            else:
                raise
    if payload is None:
        raise UpstreamError("Expected JSON ranking response")

    choices = payload.get("choices") or []
    text = ""
    if choices:
        text = (choices[0].get("message") or {}).get("content") or ""
    index = _parse_choice(text, len(responses))
    return responses[index].content, {"winner": index, "members": len(responses)}
