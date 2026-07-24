"""Panel fan-out and graceful degradation."""

from __future__ import annotations

import asyncio
import copy
import logging
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from openfusion.cache import mark_cache_breakpoint
from openfusion.config import OpenFusionConfig, PanelMember, Strategy
from openfusion.cost import CostPolicy, RequestPhase
from openfusion.errors import UpstreamError
from openfusion.metrics import METRICS
from openfusion.prompt_builder import extract_system_instructions, render_transcript
from openfusion.tools import apply_web_tools
from openfusion.upstream import UpstreamClient, extract_response_usage, sanitize_upstream_body

logger = logging.getLogger(__name__)





# Default input context budget (tokens) when PanelMember.max_input_tokens
# is not set and the model name is not in _MODEL_CONTEXT_TOKENS.
_FALLBACK_CONTEXT_TOKENS = 131072
# Reserve for the model's reply. The L2 packet itself is allowed to fill
# (context - this) tokens; output is capped separately by panel_max_tokens.
_OUTPUT_RESERVE_TOKENS = 4096
# Rough chars-per-token for budget math when exact tokenizer isn't available.
# Underestimates for code, overestimates for English ??conservative either way.
_CHARS_PER_TOKEN = 4

# Per-model input context windows (tokens). Used as a fallback when
# PanelMember.max_input_tokens is not configured, so deployments still get
# sensible direct truncation without manually curating every member.
# Keys are matched as lowercase substrings against member.model.
_MODEL_CONTEXT_TOKENS: dict[str, int] = {
    # Anthropic
    "claude-3-5-sonnet": 200000,
    "claude-sonnet-5": 200000,
    "claude-4": 200000,
    "claude-opus-5": 200000,
    "claude-3-haiku": 200000,
    # OpenAI
    "gpt-4o": 128000,
    "gpt-4.1": 1000000,
    "gpt-4-turbo": 128000,
    "gpt-3.5-turbo": 16385,
    # Google
    "gemini-1.5-pro": 2097152,
    "gemini-1.5-flash": 1048576,
    "gemini-2": 1048576,
    # Zhipu / GLM
    "glm-5.2": 131072,
    "glm-4-plus": 131072,
    "glm-4v": 8192,
    # MiniMax
    "minimax-m3": 1000000,
    "minimax-text-01": 1000000,
    # DeepSeek
    "deepseek-v4-pro": 1000000,
    "deepseek-v3": 64000,
    "deepseek-r1": 64000,
    # Alibaba
    "qwen3": 128000,
    "qwen2.5": 131072,
    "qwen-max": 32000,
    # OpenRouter / generic proxies
    "claude": 200000,
    "gemini": 1048576,
    "kimi": 128000,
}


def resolve_member_context_tokens(member: "PanelMember") -> int:
    """Resolve the input context budget (tokens) for a panel member.

    Priority:
      1. PanelMember.max_input_tokens (explicit deployment config)
      2. _MODEL_CONTEXT_TOKENS lookup by model name substring
      3. _FALLBACK_CONTEXT_TOKENS
    """
    if member.max_input_tokens is not None:
        return member.max_input_tokens
    model_lower = member.model.lower()
    for pattern, tokens in _MODEL_CONTEXT_TOKENS.items():
        if pattern in model_lower:
            return tokens
    return _FALLBACK_CONTEXT_TOKENS


def _extract_text(content: Any) -> str:
    """Best-effort text extraction from a message content field."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                t = part.get("text")
                if isinstance(t, str):
                    parts.append(t)
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    return ""


def _message_text_length(message: dict[str, Any]) -> int:
    """Approximate text length of a single message."""
    return len(_extract_text(message.get("content")))


def _truncate_messages_for_member(
    messages: list[dict[str, Any]],
    member: "PanelMember",
    *,
    output_reserve_tokens: int = _OUTPUT_RESERVE_TOKENS,
) -> list[dict[str, Any]]:
    """Return a copy of *messages* truncated to fit *member*'s input context.

    System messages are always preserved. Non-system messages are kept in
    original order while they fit; if they overflow the budget, the middle
    messages are replaced with a sentinel that marks the truncation. This
    keeps the first and last turns, which usually carry the most relevant
    task framing and final instructions.
    """
    if not messages:
        return []

    ctx_tokens = resolve_member_context_tokens(member)
    # Reserve headroom for the model's reply plus a small framing overhead.
    available_chars = max(
        1024,
        (ctx_tokens - output_reserve_tokens) * _CHARS_PER_TOKEN - 256,
    )

    system_messages = [copy.deepcopy(m) for m in messages if m.get("role") == "system"]
    non_system = [copy.deepcopy(m) for m in messages if m.get("role") != "system"]

    system_chars = sum(_message_text_length(m) for m in system_messages)
    budget_remaining = max(0, available_chars - system_chars)

    # Fast path: everything fits.
    total_non_system = sum(_message_text_length(m) for m in non_system)
    if total_non_system <= budget_remaining:
        return system_messages + non_system

    # Need to drop some middle messages. Always keep the first and last turn.
    if len(non_system) <= 2:
        # Even the first/last pair overflows; truncate each in place by
        # keeping a head+tail split of their combined text.
        return _truncate_two_messages(system_messages, non_system, budget_remaining, member.model, ctx_tokens)

    kept: list[dict[str, Any]] = [non_system[0]]
    budget_remaining -= _message_text_length(non_system[0])
    tail_candidates = list(reversed(non_system[1:]))
    tail_kept: list[dict[str, Any]] = []
    for msg in tail_candidates:
        cost = _message_text_length(msg)
        if cost <= budget_remaining:
            tail_kept.append(msg)
            budget_remaining -= cost
        else:
            break
    tail_kept.reverse()

    if not tail_kept:
        # First message alone consumed the budget; fall back to head+tail
        # truncation of the first/last pair.
        return _truncate_two_messages(
            system_messages, non_system, max(0, available_chars - system_chars),
            member.model, ctx_tokens,
        )

    sentinel = {
        "role": "user",
        "content": (
            f"... [context truncated to fit {member.model}'s "
            f"{ctx_tokens}-token context window; middle messages omitted] ..."
        ),
    }
    return system_messages + kept + [sentinel] + tail_kept


def _truncate_two_messages(
    system_messages: list[dict[str, Any]],
    non_system: list[dict[str, Any]],
    budget_chars: int,
    model: str,
    ctx_tokens: int,
) -> list[dict[str, Any]]:
    """Head+tail truncate a single overflowing message (or first/last pair)."""
    combined_text = "\n\n".join(_extract_text(m.get("content")) for m in non_system)
    if len(combined_text) <= budget_chars:
        return system_messages + non_system
    keep = max(200, budget_chars - 64)
    head = keep // 2
    tail = keep - head
    truncated = (
        combined_text[:head]
        + f"\n\n... [context truncated to fit {model}'s {ctx_tokens}-token context window] ...\n\n"
        + combined_text[-tail:]
    )
    return system_messages + [{"role": "user", "content": truncated}]


@dataclass
class MemberResponse:
    label: str
    content: str
    model: str
    usage: dict[str, float] | None = None
    raw: dict[str, Any] | None = None
    elapsed_ms: int | None = None


@dataclass
class MemberFailure:
    label: str
    reason: str
    status_code: int | None = None
    elapsed_ms: int | None = None


@dataclass
class PanelResult:
    responses: list[MemberResponse] = field(default_factory=list)
    failures: list[MemberFailure] = field(default_factory=list)

    @property
    def usage_total(self) -> dict[str, float] | None:
        prompt = completion = 0
        cost = 0.0
        found = False
        has_cost = False
        for response in self.responses:
            if response.usage:
                found = True
                prompt += int(response.usage.get("prompt_tokens", 0))
                completion += int(response.usage.get("completion_tokens", 0))
                if "cost" in response.usage:
                    has_cost = True
                    cost += float(response.usage["cost"])
        if not found:
            return None
        total: dict[str, float] = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }
        if has_cost:
            total["cost"] = cost
        return total


def _count_successes(done: set["asyncio.Task[Any]"]) -> int:
    """Count wave tasks that finished with a successful MemberResponse."""
    count = 0
    for task in done:
        if task.cancelled() or task.exception() is not None:
            continue
        if isinstance(task.result(), MemberResponse):
            count += 1
    return count


def expand_layer1_members(config: OpenFusionConfig) -> list[tuple[PanelMember, dict[str, Any]]]:
    """Expand Layer 1 panel members. For Strategy.TWO_LAYER, hard-fail on any
    configured L1 member with an empty API key to enforce the 'no skip path'
    invariant. For other strategies, skip-and-warn (preserve single-layer
    flexibility)."""
    for m in config.layer1_panel:
        if not (m.api_key and m.api_key.strip()):
            reason = "empty API key (env var not set?)"
            if config.strategy == Strategy.TWO_LAYER:
                logger.error(
                    "OpenFusion 1M MoA L1 FAIL: label=%s model=%s status=skipped reason=%s",
                    m.label or m.model, m.model, reason,
                )
                raise UpstreamError(
                    f"OpenFusion 1M MoA: Layer 1 panel member '{m.label or m.model}' "
                    f"(model={m.model}) has an empty API key. "
                    f"Set the corresponding env var to enable it; the two-layer "
                    f"strategy refuses to silently skip configured members."
                )
            logger.warning(
                "Skipping Layer 1 panel member '%s' (model=%s): %s",
                m.label or m.model, m.model, reason,
            )
    active = [m for m in config.layer1_panel if m.api_key and m.api_key.strip()]
    return [(m, {}) for m in active]


def expand_layer2_members(config: OpenFusionConfig) -> list[tuple[PanelMember, dict[str, Any]]]:
    """Expand Layer 2 panel members. For Strategy.TWO_LAYER, hard-fail on any
    configured L2 member with an empty API key to enforce the 'no skip path'
    invariant. For other strategies, skip-and-warn (preserve single-layer
    flexibility)."""
    for m in config.layer2_panel:
        if not (m.api_key and m.api_key.strip()):
            reason = "empty API key (env var not set?)"
            if config.strategy == Strategy.TWO_LAYER:
                logger.error(
                    "OpenFusion 1M MoA L2 FAIL: label=%s model=%s status=skipped reason=%s",
                    m.label or m.model, m.model, reason,
                )
                raise UpstreamError(
                    f"OpenFusion 1M MoA: Layer 2 panel member '{m.label or m.model}' "
                    f"(model={m.model}) has an empty API key. "
                    f"Set the corresponding env var to enable it; the two-layer "
                    f"strategy refuses to silently skip configured members."
                )
            logger.warning(
                "Skipping Layer 2 panel member '%s' (model=%s): %s",
                m.label or m.model, m.model, reason,
            )
    active = [m for m in config.layer2_panel if m.api_key and m.api_key.strip()]
    return [(m, {}) for m in active]


def expand_panel_members(config: OpenFusionConfig) -> list[tuple[PanelMember, dict[str, Any]]]:
    """Return panel members with per-member sampling overrides, skipping those with empty API keys."""
    if config.strategy == Strategy.TWO_LAYER:
        l1 = [m for m, _ in expand_layer1_members(config)]
        l2 = [m for m, _ in expand_layer2_members(config)] if hasattr(config, "layer2_panel") else []
        return [(m, {}) for m in l1 + l2]
    active_panel: list[PanelMember] = []
    for m in config.panel:
        if m.api_key and m.api_key.strip():
            active_panel.append(m)
        else:
            logger.warning(
                "Skipping panel member '%s' (model=%s): empty API key. "
                "Set the corresponding env var to enable it.",
                m.label or m.model,
                m.model,
            )
    if config.strategy == Strategy.SELF_FUSION:
        if not active_panel:
            raise UpstreamError("Self-fusion requires at least one active panel member in config")
        base_member = active_panel[0]
        spread = config.self_fusion.temperature_spread
        members: list[tuple[PanelMember, dict[str, Any]]] = []
        for index in range(config.self_fusion.n):
            temperature = spread[index % len(spread)]
            overrides: dict[str, Any] = {"temperature": temperature}
            if config.self_fusion.seed_offset:
                overrides["seed"] = index + 1
            label = base_member.label or base_member.model
            member = base_member.model_copy(
                update={"label": f"{label}-{index + 1}"},
            )
            members.append((member, overrides))
        return members

    return [(member, {}) for member in active_panel]


def _strip_think(content: str) -> str:
    """Remove inline chain-of-thought some models embed as <think>...</think> or <thought>...</thought>.

    Keeps only the answer that follows the (last) think/thought block. Models like MiniMax
    and Gemma put reasoning directly in ``content`` instead of a separate field; without this,
    the judge would wade through a member's raw reasoning as if it were the answer.
    """
    if "</think>" in content:
        content = content.rsplit("</think>", 1)[1]
    elif "<think>" in content:
        return ""  # unterminated think block ??no answer reached

    if "</thought>" in content:
        content = content.rsplit("</thought>", 1)[1]
    elif "<thought>" in content:
        return ""  # unterminated thought block ??no answer reached

    return content.strip()


def _extract_content(payload: dict[str, Any], *, strip_thinking: bool = True) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content")

    # Capture tool_calls from the panel member and format as readable text for the judge.
    tool_calls = message.get("tool_calls")
    if tool_calls and isinstance(tool_calls, list):
        tc_text = "\n".join(
            f"[Proposed tool call: {tc.get('function', {}).get('name', '?')}({tc.get('function', {}).get('arguments', '{}')})]"
            for tc in tool_calls
            if isinstance(tc, dict)
        )
        content = f"{tc_text}\n{content}" if content else tc_text

    if reasoning and not strip_thinking:
        return f"<think>\n{reasoning}\n</think>\n\n{content}"
    if not isinstance(content, str):
        return ""
    return _strip_think(content) if strip_thinking else content


async def _call_member(
    client: UpstreamClient,
    member: PanelMember,
    request_body: dict[str, Any],
    config: OpenFusionConfig,
    overrides: dict[str, Any],
    *,
    timeout: float,
    cancel_event: asyncio.Event,
    apply_tools: bool = True,
) -> MemberResponse:
    body = copy.deepcopy(request_body)
    body.pop("model", None)
    body.pop("stream", None)
    body = CostPolicy(config.cost_controls).apply_token_limit(
        body,
        RequestPhase.PANEL,
        reject_over_limit=False,
    )
    for key in ("temperature", "seed"):
        if key in overrides:
            body[key] = overrides[key]

    # Give panel members server-side web search when configured, so they can
    # gather complementary evidence for the judge to synthesize. Synthesis-only
    # calls (cascade rungs) opt out via apply_tools.
    if apply_tools:
        body = apply_web_tools(body, config.tools)

    # Mark the shared prefix so self-fusion's N samples reuse a cached prompt.
    if config.cache.enabled:
        body = mark_cache_breakpoint(body)

    # Per-member extra body: override base fields, or drop one by setting it null
    # (e.g. nemotron-super rejects `thinking`, so its config nulls it out).
    if member.extra_body:
        for key, value in member.extra_body.items():
            if value is None:
                body.pop(key, None)
            else:
                body[key] = value

    # Truncate conversation context to fit this member's input context window
    # before sending it upstream. This keeps each panel member usable even when
    # the incoming request is larger than its max context, rather than letting
    # the upstream provider reject the call.
    raw_messages = body.get("messages")
    if isinstance(raw_messages, list) and raw_messages:
        body["messages"] = _truncate_messages_for_member(raw_messages, member)

    # Defensive body cleanup for non-streaming panel calls ??see sanitize_upstream_body
    # in upstream.py for the per-field rationale.
    body = sanitize_upstream_body(body, streaming=False, base_url=member.base_url)

    deadline = asyncio.get_running_loop().time() + timeout
    attempt = 0
    while True:
        if cancel_event.is_set():
            raise asyncio.CancelledError()
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError(f"Member {member.label} exceeded timeout")

        try:
            payload = await asyncio.wait_for(
                client.chat_completion(
                    member,
                    body,
                    stream=False,
                    timeout=remaining,
                    phase=RequestPhase.PANEL,
                ),
                timeout=remaining,
            )
            if not isinstance(payload, dict):
                raise UpstreamError("Expected non-streaming upstream response")
            content = _extract_content(payload, strip_thinking=config.strip_thinking)
            if not content or not content.strip():
                raise UpstreamError("empty response from panel member")
            return MemberResponse(
                label=member.label or member.model,
                content=content,
                model=member.model,
                usage=extract_response_usage(payload),
                raw=payload,
            )
        except UpstreamError as exc:
            if exc.upstream_status_code == 429 and attempt < 3:
                attempt += 1
                backoff = min(2**attempt + random.random(), 8.0)
                if cancel_event.is_set():
                    raise asyncio.CancelledError() from exc
                # Cap the retry sleep against the remaining per-call deadline,
                # so a long 429 backoff can't blow past the caller's budget.
                remaining_after_backoff = deadline - asyncio.get_running_loop().time()
                sleep_for = min(backoff, max(0.0, remaining_after_backoff))
                if sleep_for <= 0:
                    raise TimeoutError(
                        f"Member {member.label} exceeded timeout (429 backoff would exceed budget)"
                    )
                await asyncio.sleep(sleep_for)
                continue
            raise


DEBATE_INSTRUCTION = (
    "You previously answered the request below. Here are other independent experts' "
    "answers to the same request. Consider where they are stronger, correct any of your "
    "mistakes, and incorporate anything they got right. Then write your single improved "
    "answer. Do not mention the other experts or that you revised."
)


def _build_revision_messages(
    original_messages: list[dict[str, Any]],
    own: MemberResponse,
    peers: list[MemberResponse],
) -> list[dict[str, Any]]:
    peer_text = "\n\n".join(f"### Expert {i + 1}\n{peer.content}" for i, peer in enumerate(peers))
    transcript = render_transcript(original_messages)
    system_text = extract_system_instructions(original_messages)
    prompt = f"{DEBATE_INSTRUCTION}\n\nOriginal request:\n{transcript}"
    if system_text:
        prompt += "\n\n### Original system instructions (must be honored)\n" + system_text
    prompt += (
        f"\n\nYour previous answer:\n{own.content}\n\n"
        f"Other experts' answers:\n{peer_text}"
    )
    return [{"role": "user", "content": prompt}]


async def _run_debate_round(
    request_body: dict[str, Any],
    panel: PanelResult,
    members_by_label: dict[str, tuple[PanelMember, dict[str, Any]]],
    config: OpenFusionConfig,
    client: UpstreamClient,
    *,
    timeout: float,
    cancel_event: asyncio.Event,
) -> PanelResult:
    """One refinement round: each member revises after seeing its peers' answers."""
    original_messages = request_body.get("messages")
    if not isinstance(original_messages, list):
        return panel
    current = panel.responses

    async def revise(response: MemberResponse) -> MemberResponse:
        member_overrides = members_by_label.get(response.label)
        if member_overrides is None:
            return response
        member, overrides = member_overrides
        peers = [r for r in current if r.label != response.label]
        if not peers:
            return response
        revise_body = copy.deepcopy(request_body)
        revise_body["messages"] = _build_revision_messages(original_messages, response, peers)
        try:
            revised = await _call_member(
                client,
                member,
                revise_body,
                config,
                overrides,
                timeout=timeout,
                cancel_event=cancel_event,
            )
        except (UpstreamError, TimeoutError):
            return response  # keep the first-round answer if revision fails
        # Carry forward token usage so cost reflects both rounds.
        if revised.usage and response.usage:
            for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cost"):
                if key in response.usage:
                    revised.usage[key] = revised.usage.get(key, 0) + response.usage[key]
        return revised

    revised = await asyncio.gather(*(revise(r) for r in current))
    return PanelResult(responses=list(revised), failures=panel.failures)


async def gather_panel(
    request_body: dict[str, Any],
    config: OpenFusionConfig,
    client: UpstreamClient,
    *,
    cancel_event: asyncio.Event | None = None,
    on_member: Callable[[str, str, bool, str], Awaitable[None]] | None = None,
) -> PanelResult:
    """Fan out to all panel members concurrently with graceful degradation.

    Supports two-layer panel fanning where layer 1 models (e.g. 1M context models)
    are queried first, and layer 2 models (smaller context models) receive a compact
    synthesis packet containing the original user task (last 3000 chars) + layer 1
    outputs.
    """
    cancel = cancel_event or asyncio.Event()
    timeout = config.timeouts.member_seconds

    async def run_member(
        member: PanelMember,
        overrides: dict[str, Any],
        m_body: dict[str, Any],
        m_config: OpenFusionConfig,
    ) -> MemberResponse | MemberFailure:
        label = member.label or member.model
        started = asyncio.get_running_loop().time()
        outcome: MemberResponse | MemberFailure
        try:
            outcome = await _call_member(
                client,
                member,
                m_body,
                m_config,
                overrides,
                timeout=_member_timeout_for_wave(),
                cancel_event=cancel,
            )
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            outcome = MemberFailure(label=label, reason=str(exc))
        except UpstreamError as exc:
            outcome = MemberFailure(
                label=label,
                reason=str(exc),
                status_code=exc.upstream_status_code,
            )
        except Exception as exc:  # noqa: BLE001 - degrade per member
            outcome = MemberFailure(label=label, reason=str(exc))
        outcome.elapsed_ms = int((asyncio.get_running_loop().time() - started) * 1000)
        if on_member is not None:
            ok = isinstance(outcome, MemberResponse)
            content = outcome.content if isinstance(outcome, MemberResponse) else ""
            await on_member(label, member.model, ok, content)
        return outcome
    # Whole-panel wall-clock budget. Independent of `member_seconds` (which is a
    # per-call ceiling): `total_seconds` caps the entire gather across retries,
    # two-layer waves, and any debate rounds that follow. If the deadline
    # elapses mid-wave, surviving tasks are recorded as MemberFailure so the
    # request still synthesizes from any completed members.
    total_budget: float | None = config.timeouts.total_seconds
    _loop = asyncio.get_running_loop()
    panel_deadline: float | None = (
        _loop.time() + total_budget if total_budget is not None else None
    )

    def _remaining_budget() -> float | None:
        """Seconds left on the panel-wide deadline, or None if no cap."""
        if panel_deadline is None:
            return None
        return max(0.0, panel_deadline - _loop.time())

    def _member_timeout_for_wave() -> float:
        """Per-call timeout for the next wave: min(member_seconds, remaining total)."""
        remaining = _remaining_budget()
        if remaining is None:
            return timeout
        return min(timeout, remaining) if remaining > 0 else 0.0

    async def _await_wave(
        tasks: list[asyncio.Task[Any]],
        *,
        quorum: int | None = None,
        grace_seconds: float = 0.0,
    ) -> tuple[list[Any], list[asyncio.Task[Any]]]:
        """Wait for `tasks` until they finish OR the panel deadline elapses.

        Returns the survivors' resolved values/exceptions and the list of
        tasks that were still pending at the deadline (after cancel). The
        caller records pending tasks as MemberFailure so already-completed
        work isn't discarded on a deadline overrun.

        BOTH outcomes AND pending are returned in the SAME ORDER as the
        input `tasks` list. `asyncio.wait` returns sets, so we rebuild the
        ordered lists from the original `tasks` rather than from `done` or
        `pending`. Callers (judge synthesis, progress events, failure
        summaries, tests) all rely on stable, config-order iteration.

        When `quorum` is set (0 < quorum < len(tasks)), the wave may return
        early: once `quorum` tasks have SUCCEEDED (produced a MemberResponse),
        the rest get `grace_seconds` to finish and are then cancelled with a
        distinct reason (read by _partition_outcomes via the
        `_openfusion_cancel_reason` task attribute ??the same pattern
        opensquilla uses for its ensemble quorum grace). Failures never count
        toward quorum, so an unreachable quorum degrades to waiting for all.

        If gather_panel itself is cancelled (e.g. client disconnect), all
        spawned member tasks are cancelled and drained before the
        CancelledError propagates ??otherwise in-flight HTTP retries keep
        burning provider tokens on a request the client no longer cares about.
        """
        if not tasks:
            return [], []
        use_quorum = quorum is not None and 0 < quorum < len(tasks)
        done: set[asyncio.Task[Any]] = set()
        pending: set[asyncio.Task[Any]] = set(tasks)
        try:
            if not use_quorum:
                # timeout=None (no total budget) and timeout=remaining collapse
                # into one call: asyncio.wait(timeout=None) waits indefinitely.
                done, pending = await asyncio.wait(
                    tasks, timeout=_remaining_budget(), return_when=asyncio.ALL_COMPLETED
                )
            else:
                while pending:
                    remaining = _remaining_budget()
                    if remaining is not None and remaining <= 0:
                        break
                    just_done, pending = await asyncio.wait(
                        pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
                    )
                    done |= just_done
                    if not just_done:
                        break  # deadline elapsed with tasks still pending
                    if _count_successes(done) >= quorum:
                        break
                if pending and _count_successes(done) >= quorum:
                    remaining = _remaining_budget()
                    grace = (
                        grace_seconds
                        if remaining is None
                        else min(grace_seconds, remaining)
                    )
                    just_done, pending = await asyncio.wait(
                        pending, timeout=grace, return_when=asyncio.ALL_COMPLETED
                    )
                    done |= just_done
                    for task in pending:
                        setattr(
                            task,
                            "_openfusion_cancel_reason",
                            f"cancelled after quorum of {quorum} member(s) "
                            f"reached (grace {grace_seconds:g}s)",
                        )
        except BaseException:
            # Client cancel (or any unexpected exception during the wait).
            # Ensure no child task outlives us: cancel every task we own,
            # then drain so cancellation actually takes effect, then re-raise.
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            raise
        # Deadline path (no exception): cancel the wait's pending set and
        # drain so each child finishes its CancelledError before we inspect
        # the done set. Tasks still running but reported as `done` (i.e.
        # finished naturally between the timeout and this line) are left
        # alone ??they may carry real outcomes.
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        # Reconstruct both outcomes and pending in the ORIGINAL config order,
        # not the (set) iteration order returned by asyncio.wait.
        outcomes: list[Any] = []
        ordered_pending: list[asyncio.Task[Any]] = []
        for task in tasks:
            if task in done:
                if task.cancelled():
                    # Defensive: a task completed-as-cancelled should not
                    # happen here (we cancelled `pending`, not `done`), but
                    # treat it as a timeout-style failure rather than crash.
                    outcomes.append(asyncio.TimeoutError())
                    continue
                exc = task.exception()
                outcomes.append(exc if exc is not None else task.result())
            elif task in pending:
                ordered_pending.append(task)
        return outcomes, ordered_pending

    async def _notify_deadline_failures(
        pending: list[asyncio.Task[Any]],
        task_meta: dict[asyncio.Task[Any], tuple[str, str]],
    ) -> None:
        """Fire `on_member` for tasks cancelled by the panel-wide deadline.

        `run_member` normally fires the progress callback for both successes
        and pre-deadline failures. Tasks that miss the panel total_seconds
        deadline are cancelled by `_await_wave` and never reach that point,
        so streaming progress would jump from "N completed" straight to
        synthesis with no failure event. This helper closes that gap by
        emitting one `on_member(label, model, ok=False, content="")` per
        timed-out task, in the same order pending was returned.
        """
        if on_member is None:
            return
        for task in pending:
            label, model = task_meta.get(task, (task.get_name() or "unknown", "unknown"))
            try:
                await on_member(label, model, False, "")
            except Exception as exc:  # noqa: BLE001 - progress callback must never break the panel
                logger.warning(
                    "on_member callback raised for deadline-failed label=%s: %s",
                    label, exc,
                )

    def _partition_outcomes(
        outcomes: list[Any], pending: list[asyncio.Task[Any]]
    ) -> tuple[list[MemberResponse], list[MemberFailure]]:
        responses: list[MemberResponse] = []
        failures: list[MemberFailure] = []
        for outcome in outcomes:
            if isinstance(outcome, MemberResponse):
                responses.append(outcome)
            elif isinstance(outcome, MemberFailure):
                failures.append(outcome)
            elif isinstance(outcome, asyncio.CancelledError):
                raise outcome
            elif isinstance(outcome, Exception):
                failures.append(MemberFailure(label="unknown", reason=str(outcome)))
        # Tasks still running when the panel deadline hit become
        # MemberFailure(timeout). Their cancellation in _await_wave is what
        # causes them to end up in `pending`.
        for task in pending:
            label = task.get_name() or "unknown"
            failures.append(
                MemberFailure(
                    label=label,
                    reason=getattr(
                        task, "_openfusion_cancel_reason", "panel total timeout reached"
                    ),
                )
            )
        return responses, failures

    # --- Cascade Strategy Execution Flow ---
    # Sequential tier-ladder aggregation. Proposals run concurrently; rungs
    # aggregate ascending by tier. The final rung is the judge synthesis
    # (auto-derived by resolve_strategy_config), so run_cascade returns a
    # 2-element PanelResult that the existing synthesize path fuses.
    if config.strategy == Strategy.CASCADE:
        from openfusion.cascade import run_cascade  # lazy: avoid circular import

        return await run_cascade(
            request_body,
            config,
            client,
            cancel_event=cancel,
            on_member=on_member,
            run_member=run_member,
            await_wave=_await_wave,
            notify_deadline_failures=_notify_deadline_failures,
            remaining_budget=_remaining_budget,
            member_timeout=_member_timeout_for_wave,
        )

    # --- Two-Layer Strategy Execution Flow ---
    if config.strategy == Strategy.TWO_LAYER:
        # Fallback: if layer1_panel is empty, derive both layers from config.panel
        # by separating 1M context models (L1) from the rest (L2).
        # Fallback: if layer1_panel is empty, derive both layers from config.panel
        # by separating 1M context models (L1) from the rest (L2).
        # Strict mode: if no 1M-class model is found, we hard-fail rather
        # than silently reclassifying non-1M models into L1 (which would
        # defeat the context-window purpose of the two-layer flow).
        if not config.layer1_panel:
            l1_set = {"deepseek-v4-pro", "minimax-m3", "nemotron-3-super", "gemini-3.1-pro-preview"}
            l1 = []
            l2 = []
            for member in config.panel:
                model_lower = member.model.lower()
                if any(name in model_lower for name in l1_set):
                    l1.append(member)
                else:
                    l2.append(member)
            if not l1:
                raise UpstreamError(
                    "OpenFusion 1M MoA requires at least one 1M-context Layer 1 model "
                    "(deepseek-v4-pro, minimax-m3, nemotron-3-super, or gemini-3.1-pro-preview), "
                    "but none were found in the configured panel. "
                    "Set layer1_panel explicitly in openfusion.yaml or add a 1M-context model."
                )
            # Create a local copy to avoid mutating the shared config object.
            config = config.model_copy(update={
                "layer1_panel": l1,
                "layer2_panel": l2,
            })

        l1_members = expand_layer1_members(config)
        if not l1_members:
            raise UpstreamError("No active Layer 1 panel members configured for two_layer strategy")

        # Wave 1: Run Layer 1 models
        l1_config = config.model_copy(update={"strip_thinking": False})
        l1_tasks = [
            asyncio.create_task(
                run_member(m, o, request_body, l1_config),
                name=f"L1:{m.label or m.model}",
            )
            for m, o in l1_members
        ]
        l1_task_meta: dict[asyncio.Task[Any], tuple[str, str]] = {
            task: (m.label or m.model, m.model)
            for task, (m, _) in zip(l1_tasks, l1_members, strict=True)
        }
        # Wave 1: Run Layer 1 models (bounded by the panel-wide deadline).
        l1_outcomes, l1_pending = await _await_wave(l1_tasks)
        await _notify_deadline_failures(l1_pending, l1_task_meta)
        l1_responses, l1_failures = _partition_outcomes(l1_outcomes, l1_pending)

        # Structured logging of Layer 1 outcomes (per-member success/failure).
        for resp in l1_responses:
            logger.info(
                "OpenFusion 1M MoA L1 ok: label=%s model=%s len=%d",
                resp.label, resp.model, len(resp.content),
            )
        for fail in l1_failures:
            logger.warning(
                "OpenFusion 1M MoA L1 FAIL/SKIP: label=%s status=%s reason=%s",
                fail.label,
                fail.status_code,
                fail.reason,
            )
        logger.info(
            "OpenFusion 1M MoA L1 summary: succeeded=%d failed=%d total=%d",
            len(l1_responses), len(l1_failures), len(l1_responses) + len(l1_failures),
        )

        # Two-layer failure handling. Default (strict_two_layer=False) drops
        # failed members and continues with survivors ??graceful degradation,
        # matching single-layer panel behavior. Strict mode (legacy) hard-fails
        # the entire request when any configured member fails.
        if l1_failures:
            if config.strict_two_layer:
                reasons = "; ".join(f"{f.label}: {f.reason}" for f in l1_failures)
                raise UpstreamError(
                    f"OpenFusion 1M MoA: one or more Layer 1 members failed: {reasons}"
                )
            for fail in l1_failures:
                logger.warning(
                    "OpenFusion 1M MoA L1 SKIPPED (non-strict): label=%s status=%s reason=%s",
                    fail.label,
                    fail.status_code,
                    fail.reason,
                )
        if not l1_responses:
            reasons = "; ".join(f"{f.label}: {f.reason}" for f in l1_failures)
            raise UpstreamError(f"All Layer 1 panel members failed: {reasons}")

        l2_members = expand_layer2_members(config)
        # Strict mode: if no L2 members are configured/active, we hard-fail
        # rather than silently returning un-synthesized L1 responses.
        # This guarantees that the two-layer flow always routes through L2.
        if not l2_members:
            raise UpstreamError(
                "OpenFusion 1M MoA requires at least one active Layer 2 panel member, "
                "but none are configured. Set layer2_panel in openfusion.yaml or provide "
                "a non-empty api_key for a configured Layer 2 model."
            )

        # Build the L1 expert-answer block (shared across all L2 members).
        l1_text = "\n\n".join(f"### Expert {resp.label}\n{resp.content}" for resp in l1_responses)
        original_messages = request_body.get("messages") or []
        transcript = render_transcript(original_messages)
        system_text = extract_system_instructions(original_messages)
        user_msg = transcript
        if system_text:
            user_msg += "\n\n### Original system instructions (must be honored)\n" + system_text

        # Static prompt template fragments. Sizes are in characters; the actual
        # per-L2 budget math uses token estimates via _CHARS_PER_TOKEN.
        _l2_instruction = (
            "Your task: Synthesize these expert answers to write the final, "
            "most accurate response. Identify consensus, resolve contradictions, "
            "and incorporate unique insights."
        )
        _l2_header = "Original User Request:\n"
        _l2_sep1 = "\n\nHere are the first-stage expert answers to the request:\n"
        _l2_sep2 = "\n\n"
        _fixed_overhead_chars = (
            len(_l2_header) + len(_l2_sep1) + len(_l2_sep2) + len(_l2_instruction)
        )

        # Per-L2-member user_budget (chars available for the user task after
        # subtracting L1 packet + framing overhead). We use this to decide
        # whether a compressor call is needed.
        def _user_budget_chars(ctx_tokens: int) -> int:
            budget = max(1024, (ctx_tokens - _OUTPUT_RESERVE_TOKENS) * _CHARS_PER_TOKEN)
            return max(0, budget - len(l1_text) - _fixed_overhead_chars)

        # Detect: would any L2 need to truncate the user message?
        needs_compression = False
        min_user_budget_chars = float("inf")
        if config.compressor is not None and user_msg:
            for member, _ in l2_members:
                ctx = resolve_member_context_tokens(member)
                b = _user_budget_chars(ctx)
                min_user_budget_chars = min(min_user_budget_chars, b)
            if len(user_msg) > min_user_budget_chars:
                needs_compression = True

        # If compression is needed, fire ONE shared call to the configured
        # compressor model. Result is shared across all L2 members.
        compressed_user_msg: str | None = None
        if needs_compression and config.compressor is not None and client is not None:
            target_chars = max(512, int(min_user_budget_chars))
            compressor_member = PanelMember(
                base_url=config.compressor.base_url,
                api_key=config.compressor.api_key,
                model=config.compressor.model,
                label=config.compressor.label or "compressor",
                max_input_tokens=config.compressor.max_input_tokens,
                extra_body=config.compressor.extra_body,
            )
            compress_prompt = (
                "You are a context compressor. Below is a user request that may be too long "
                f"to fit a downstream model's context window (target size: ~{target_chars} characters). "
                "Produce a compressed version of the user's request that preserves all the facts, "
                "constraints, code blocks, and key details needed to answer it. Keep the same language. "
                "Do not add commentary, headers, or metadata ??output ONLY the compressed request, "
                f"aiming for under {target_chars} characters.\n\n"
                "---- USER REQUEST ----\n"
                f"{user_msg}\n"
                "---- END USER REQUEST ----\n"
            )
            # Respect the panel-wide total_seconds budget: if the deadline has
            # already passed (e.g. L1 ate the whole budget), skip compression
            # entirely and let L2 fall back to per-model truncation. Firing a
            # doomed compressor call would just waste the rest of the budget
            # before L2 even starts.
            compressor_remaining = _remaining_budget()
            if compressor_remaining is not None and compressor_remaining <= 0:
                logger.warning(
                    "OpenFusion 1M MoA compressor SKIPPED: panel total_seconds "
                    "budget exhausted before L2; falling back to per-L2 truncation"
                )
            else:
                compressor_timeout = (
                    min(config.timeouts.member_seconds, compressor_remaining)
                    if compressor_remaining is not None
                    else config.timeouts.member_seconds
                )
                try:
                    comp_resp = await client.chat_completion(
                        compressor_member,
                        {
                            "messages": [{"role": "user", "content": compress_prompt}],
                            "max_tokens": config.compressor.max_output_tokens,
                            "temperature": 0.0,
                        },
                        stream=False,
                        timeout=compressor_timeout,
                        phase="compressor",
                    )
                    if isinstance(comp_resp, dict):
                        choices = comp_resp.get("choices") or []
                        if choices:
                            msg = choices[0].get("message") or {}
                            compressed = msg.get("content")
                            if isinstance(compressed, str) and compressed.strip():
                                compressed_user_msg = compressed
                                logger.info(
                                    "OpenFusion 1M MoA compressor fired: "
                                    "in=%d chars out=%d chars target=%d",
                                    len(user_msg), len(compressed_user_msg), target_chars,
                                )
                            else:
                                logger.warning(
                                    "OpenFusion 1M MoA compressor returned empty content; "
                                    "falling back to truncation"
                                )
                except UpstreamError as exc:
                    logger.warning(
                        "OpenFusion 1M MoA compressor failed (%s); falling back to truncation",
                        exc,
                    )
                except (httpx.HTTPError, asyncio.TimeoutError, ConnectionError, OSError) as exc:
                    # Timeouts, network errors, and connection refusals are the
                    # likeliest compressor failures (it may be reading a ~1M-token
                    # input). Treat them the same as upstream errors: log and
                    # fall back to per-L2 head/tail truncation so the 1M MoA
                    # request still completes.
                    logger.warning(
                        (
                            "OpenFusion 1M MoA compressor transport error "
                            "(%s); falling back to truncation"
                        ),
                        exc,
                    )
                except Exception as exc:  # noqa: BLE001 - last-resort safety net
                    logger.warning(
                        (
                            "OpenFusion 1M MoA compressor unexpected error "
                            "(%s); falling back to truncation"
                        ),
                        exc,
                    )

        # Choose the user message for the L2 packet: compressed output if
        # available, otherwise the original (which _build_l2_body_for_member
        # will truncate per-member if it overflows).
        effective_user_msg = compressed_user_msg if compressed_user_msg is not None else user_msg

        def _build_l2_body_for_member(member: PanelMember) -> dict[str, Any]:
            """Build an L2 request body sized to the member's input context.

            Budget allocation (all in tokens; converted to chars via
            _CHARS_PER_TOKEN for truncation, since the upstream tokenizer is
            not available here):
              - _OUTPUT_RESERVE_TOKENS: headroom for the model's reply
              - L1 expert answers: never truncated (the whole point of L2 is
                to synthesize them; truncation defeats the purpose)
              - L2 instruction + prompt framing: always kept verbatim
              - user message: takes whatever budget remains; if the user msg
                overflows that budget, head+tail truncation with a sentinel
                marks the cut, proportional to the remaining budget.
            """
            ctx_tokens = resolve_member_context_tokens(member)
            budget_chars = max(
                1024,  # never go below 1k chars of user context
                (ctx_tokens - _OUTPUT_RESERVE_TOKENS) * _CHARS_PER_TOKEN,
            )
            l1_chars = len(l1_text)
            user_budget = budget_chars - l1_chars - _fixed_overhead_chars
            if user_budget < 512:
                # L1 expert answers alone exceed the model's input context.
                # Force a minimum user slot by truncating L1 to half its size
                # ??extreme corner case, log a warning.
                logger.warning(
                    "OpenFusion 1M MoA L2 fit: L1 expert answers (%d chars) leave "
                    "<512 chars for the user task in model=%s ctx=%d. Truncating L1.",
                    l1_chars, member.model, ctx_tokens,
                )
                # Rebuild l1_text truncated to fit
                per_expert_budget = max(200, (budget_chars - _fixed_overhead_chars - 512) // max(1, len(l1_responses)))
                truncated_parts = []
                for resp in l1_responses:
                    text = resp.content
                    if len(text) > per_expert_budget:
                        text = text[:per_expert_budget] + "\n...[truncated]"
                    truncated_parts.append(f"### Expert {resp.label}\n{text}")
                local_l1_text = "\n\n".join(truncated_parts)
                user_budget = budget_chars - len(local_l1_text) - _fixed_overhead_chars
            else:
                local_l1_text = l1_text

            if user_budget >= len(effective_user_msg):
                task_summary = effective_user_msg
            else:
                # Head+tail truncation with a sentinel. Keep at least 200 chars
                # on each side so both ends remain grounded. This branch only
                # fires when compressor was not configured or failed; if the
                # compressor succeeded, len(effective_user_msg) <= min budget
                # and this branch is unreachable for any L2.
                keep = max(200, user_budget - 64)  # 64 chars for the sentinel
                head = keep // 2
                tail = keep - head
                task_summary = (
                    effective_user_msg[:head]
                    + f"\n\n... [context truncated to fit {member.model}'s {ctx_tokens}-token context window] ...\n\n"
                    + effective_user_msg[-tail:]
                )
            l2_content = (
                _l2_header + task_summary + _l2_sep1 + local_l1_text + _l2_sep2 + _l2_instruction
            )
            l2_messages = [{"role": "user", "content": l2_content}]
            member_body = copy.deepcopy(request_body)
            member_body["messages"] = l2_messages
            # Globally strip client-side tools and tool_choice from the L2 body.
            # Layer 2 is synthesis-only, so we prevent L2 models from attempting
            # native tool calling or returning 422s.
            member_body.pop("tools", None)
            member_body.pop("tool_choice", None)
            # Defensive body cleanup for non-streaming L2 calls ??see sanitize_upstream_body
            # in upstream.py for the per-field rationale.
            member_body = sanitize_upstream_body(
                member_body, streaming=False, base_url=member.base_url
            )
            return member_body

        # Wave 2: Run Layer 2 models. Each L2 member gets its own body sized to
        # its max_input_tokens so large-context models keep the full user message
        # while small-context models get a head+tail truncated user task.
        l2_config = config.model_copy(update={"strip_thinking": False})
        l2_tasks = [
            asyncio.create_task(
                run_member(m, o, _build_l2_body_for_member(m), l2_config),
                name=f"L2:{m.label or m.model}",
            )
            for m, o in l2_members
        ]
        l2_task_meta: dict[asyncio.Task[Any], tuple[str, str]] = {
            task: (m.label or m.model, m.model)
            for task, (m, _) in zip(l2_tasks, l2_members, strict=True)
        }
        # Wave 2: bounded by the same panel-wide deadline as L1.
        l2_outcomes, l2_pending = await _await_wave(l2_tasks)
        await _notify_deadline_failures(l2_pending, l2_task_meta)
        l2_responses, l2_failures = _partition_outcomes(l2_outcomes, l2_pending)
        for fail in l2_failures:
            logger.warning(
                "OpenFusion 1M MoA L2 FAIL/SKIP: label=%s status=%s reason=%s",
                fail.label,
                fail.status_code,
                fail.reason,
            )
        logger.info(
            "OpenFusion 1M MoA L2 summary: succeeded=%d failed=%d total=%d",
            len(l2_responses), len(l2_failures), len(l2_responses) + len(l2_failures),
        )

        # Two-layer L2 failure handling ??symmetric with L1 above.
        # Default (strict_two_layer=False) drops failures, continues with survivors.
        # Strict mode (legacy) hard-fails the entire request.
        if l2_failures:
            if config.strict_two_layer:
                reasons = "; ".join(f"{f.label}: {f.reason}" for f in l2_failures)
                raise UpstreamError(
                    f"OpenFusion 1M MoA: one or more Layer 2 members failed: {reasons}"
                )
            for fail in l2_failures:
                logger.warning(
                    "OpenFusion 1M MoA L2 SKIPPED (non-strict): label=%s status=%s reason=%s",
                    fail.label,
                    fail.status_code,
                    fail.reason,
                )
        if not l2_responses:
            reasons = "; ".join(f"{f.label}: {f.reason}" for f in l2_failures)
            raise UpstreamError(
                f"All Layer 2 panel members failed for OpenFusion 1M MoA: {reasons}"
            )
        result = PanelResult(responses=l2_responses, failures=l1_failures + l2_failures)
        METRICS.record_panel(succeeded=len(result.responses), failed=len(result.failures))
        return result

    # --- Standard Single-Layer Panel Flow ---
    members = expand_panel_members(config)
    if not members:
        raise UpstreamError("No panel members configured")

    tasks = [
        asyncio.create_task(
            run_member(member, overrides, request_body, config),
            name=member.label or member.model,
        )
        for member, overrides in members
    ]
    task_meta: dict[asyncio.Task[Any], tuple[str, str]] = {
        task: (member.label or member.model, member.model)
        for task, (member, _) in zip(tasks, members, strict=True)
    }
    quorum = config.quorum.min_members if config.quorum.min_members > 0 else None
    outcomes, pending = await _await_wave(
        tasks, quorum=quorum, grace_seconds=config.quorum.grace_seconds
    )
    await _notify_deadline_failures(pending, task_meta)
    responses, failures = _partition_outcomes(outcomes, pending)
    result = PanelResult(responses=responses, failures=failures)

    METRICS.record_panel(succeeded=len(result.responses), failed=len(result.failures))

    if not result.responses:
        reasons = "; ".join(f"{failure.label}: {failure.reason}" for failure in result.failures)
        raise UpstreamError(f"All panel members failed: {reasons}")

    if config.strategy == Strategy.DEBATE and len(result.responses) >= 2:
        members_by_label = {
            (member.label or member.model): (member, overrides) for member, overrides in members
        }
        remaining_rounds = config.debate.rounds
        while remaining_rounds > 0:
            if cancel.is_set():
                break
            # Honor the panel-wide total deadline: stop debate as soon as the
            # remaining budget is exhausted (or non-positive). `_member_timeout_for_wave`
            # returns min(member_seconds, remaining total), so even rounds that
            # start under-budget can't blow past `total_seconds`.
            remaining_budget = _remaining_budget()
            if remaining_budget is not None and remaining_budget <= 0:
                logger.warning(
                    (
                        "OpenFusion debate: panel total_seconds budget exhausted "
                        "after %d round(s); stopping"
                    ),
                    config.debate.rounds - remaining_rounds,
                )
                break
            result = await _run_debate_round(
                request_body,
                result,
                members_by_label,
                config,
                client,
                timeout=_member_timeout_for_wave(),
                cancel_event=cancel,
            )
            remaining_rounds -= 1

    return result


