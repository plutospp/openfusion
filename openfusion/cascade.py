"""Cascade tiered fusion — sequential aggregation ladder over tiered panel members.

All n members propose concurrently (wave 1); their proposals are then aggregated
 sequentially, ascending by tier. Rung k merges the carried-forward aggregate
 A(k-1) with tier k's own proposal P_k. The top-tier member (M_n) is both the
 final proposer and the auto-derived judge — so the ladder stops at n-1 and
 returns [A(n-1), P_n]; the existing judge/synthesize streaming path fuses
 those two blocks for the final streamed answer.

The final rung is NOT a special case: it is the existing JUDGE synthesis via
 synthesize_and_stream. This module produces the PanelResult; it must NOT do
 SSE framing or define judge prompt content for the final rung.
"""

from __future__ import annotations

import asyncio
import copy
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from openfusion.config import OpenFusionConfig, PanelMember
from openfusion.cost import CostPolicy, RequestPhase
from openfusion.errors import UpstreamError
from openfusion.metrics import METRICS
from openfusion.panel import (
    MemberFailure,
    MemberResponse,
    PanelResult,
    _call_member,
    resolve_member_context_tokens,
)
from openfusion.prompt_builder import extract_system_instructions, render_transcript
from openfusion.synthesize import _truncate_panel_responses
from openfusion.upstream import UpstreamClient, sanitize_upstream_body

logger = logging.getLogger(__name__)


# Rung system prompt: merge two candidate answers into one. Distinct from
# JUDGE_SYSTEM_PROMPT (which fuses N independent answers) because a rung input
# is structurally {consolidated-prior, fresh-independent} — the model should
# merge, not re-synthesize from scratch.
_RUNG_SYSTEM_PROMPT = (
    "You are consolidating two candidate answers to the same user request: "
    "a consolidated answer produced by earlier models, and a fresh independent "
    "answer. Merge them into the single best answer — keep what is correct, "
    "fix what is wrong, drop redundancy. Honor the original system instructions "
    "and the user's format exactly. Do not mention the process."
)


def _resolve_tiers(members: list[PanelMember]) -> list[int]:
    """Return per-member tiers. If any member sets ``tier``, all must; else
    positional index+1. (Mirrors ``resolve_strategy_config``'s rule.)"""
    has_explicit = [m.tier is not None for m in members]
    if any(has_explicit) and not all(has_explicit):
        raise ValueError(
            "Mixed tier configuration: either all panel members must set 'tier' "
            "explicitly or none may."
        )
    if all(has_explicit):
        return [m.tier for m in members]  # type: ignore[misc]
    return list(range(1, len(members) + 1))


def _build_rung_messages(
    original_messages: list[dict[str, Any]],
    aggregate_content: str,
    aggregate_label: str,
    proposal: MemberResponse,
    tier: int,
) -> list[dict[str, Any]]:
    """Build the messages for a single cascade rung call.

    The rung sees: the original system instructions (honored), the role-labeled
    conversation transcript, then the two candidate answers labelled clearly.
    """
    system_text = extract_system_instructions(original_messages)
    transcript = render_transcript(original_messages)

    system_block = ""
    if system_text:
        system_block = (
            "### Original system instructions (must be honored)\n"
            f"{system_text}\n\n"
        )

    transcript_block = ""
    if transcript:
        transcript_block = f"### Conversation\n{transcript}\n\n"

    user_content = (
        f"{system_block}{transcript_block}"
        f"### {aggregate_label}\n{aggregate_content}\n\n"
        f"### {proposal.label} answer (tier {tier})\n{proposal.content}"
    )
    return [
        {"role": "system", "content": _RUNG_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


async def _run_rung(
    request_body: dict[str, Any],
    config: OpenFusionConfig,
    client: UpstreamClient,
    member: PanelMember,
    aggregate: MemberResponse,
    proposal: MemberResponse,
    *,
    tier: int,
    timeout: float,
    cancel_event: asyncio.Event,
) -> MemberResponse:
    """Execute one cascade rung: member merges the aggregate + its own proposal.

    Returns a MemberResponse whose ``usage`` accumulates the aggregate's prior
    usage (debate pattern, panel.py:406-411) so the final aggregate handed to
    the judge carries cumulative tokens/cost.
    """
    original_messages = request_body.get("messages")
    if not isinstance(original_messages, list):
        original_messages = []

    messages = _build_rung_messages(
        original_messages,
        aggregate.content,
        aggregate.label,
        proposal,
        tier,
    )

    body = copy.deepcopy(request_body)
    body["messages"] = messages
    body.pop("model", None)
    body.pop("stream", None)
    # Rungs are synthesis-only: strip client tools (like L2, panel.py:933-936).
    body.pop("tools", None)
    body.pop("tool_choice", None)
    body.pop("functions", None)
    body.pop("function_call", None)

    # Apply panel token ceiling (clamp, don't reject — the client never sees rung output).
    body = CostPolicy(config.cost_controls).apply_token_limit(
        body, RequestPhase.PANEL, reject_over_limit=False
    )
    body = sanitize_upstream_body(body, streaming=False, base_url=member.base_url, model=member.model)

    # Truncate the aggregate + proposal if their combined size would overflow
    # this member's input context. Reuse the longest-first-halving logic so a
    # verbose low tier can't starve the transcript.
    ctx_tokens = resolve_member_context_tokens(member)
    # Rough chars-per-token (mirrors panel.py _CHARS_PER_TOKEN); reserve output.
    budget_tokens = max(1024, ctx_tokens - 4096)
    aggregate_label = aggregate.label
    proposal_label = f"{proposal.label} answer (tier {tier})"
    capped = _truncate_panel_responses(
        [(aggregate_label, aggregate.content), (proposal_label, proposal.content)],
        max_tokens=budget_tokens,
    )
    # Rebuild messages with truncated content if truncation fired.
    if any("[truncated]" in c for _, c in capped):
        agg_capped = capped[0][1]
        prop_capped = capped[1][1]
        system_text = extract_system_instructions(original_messages)
        transcript = render_transcript(original_messages)
        system_block = (
            f"### Original system instructions (must be honored)\n{system_text}\n\n"
            if system_text
            else ""
        )
        transcript_block = f"### Conversation\n{transcript}\n\n" if transcript else ""
        user_content = (
            f"{system_block}{transcript_block}"
            f"### {aggregate_label}\n{agg_capped}\n\n"
            f"### {proposal_label}\n{prop_capped}"
        )
        body["messages"] = [
            {"role": "system", "content": _RUNG_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    rung_resp = await _call_member(
        client,
        member,
        body,
        config,
        {},  # no sampling overrides for rungs
        timeout=timeout,
        cancel_event=cancel_event,
        # Rungs are synthesis-only: web tools follow the judge's setting
        # (plan §3.8), not the proposal wave's.
        apply_tools=config.tools.apply_to_judge,
    )

    # Accumulate usage so the final aggregate carries cumulative cost: the rung
    # call itself, the carried-forward aggregate, AND the proposal consumed at
    # this rung — its tokens were spent in the wave; dropping it undercounts.
    sources = [u for u in (rung_resp.usage, aggregate.usage, proposal.usage) if u]
    if sources:
        accumulated: dict[str, float] = {}
        for usage in sources:
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if key in usage:
                    accumulated[key] = accumulated.get(key, 0) + usage[key]
            if "cost" in usage:
                accumulated["cost"] = accumulated.get("cost", 0.0) + usage["cost"]
        rung_resp = MemberResponse(
            label=rung_resp.label,
            content=rung_resp.content,
            model=rung_resp.model,
            usage=accumulated,
            raw=rung_resp.raw,
        )

    return rung_resp


# Type aliases for the closure-bound helpers passed in from gather_panel.
_RunMember = Callable[..., Awaitable[MemberResponse | MemberFailure]]
_AwaitWave = Callable[
    [list["asyncio.Task[Any]"]],
    Awaitable[tuple[list[Any], list["asyncio.Task[Any]"]]],
]
_NotifyDeadlineFailures = Callable[
    [list["asyncio.Task[Any]"], dict["asyncio.Task[Any]", tuple[str, str]]],
    Awaitable[None],
]
_RemainingBudget = Callable[[], "float | None"]
_MemberTimeout = Callable[[], float]


async def run_cascade(
    request_body: dict[str, Any],
    config: OpenFusionConfig,
    client: UpstreamClient,
    *,
    cancel_event: asyncio.Event,
    on_member: Callable[[str, str, bool, str], Awaitable[None]] | None,
    run_member: _RunMember,
    await_wave: _AwaitWave,
    notify_deadline_failures: _NotifyDeadlineFailures,
    remaining_budget: _RemainingBudget,
    member_timeout: _MemberTimeout,
) -> PanelResult:
    """Execute the cascade tier-ladder aggregation.

    1. Proposal wave: all n members propose concurrently (reuse single-layer
       fan-out). Proposals depend only on the user request, so running them
       concurrently minimizes latency without sacrificing independence.
    2. Ladder: sequential rungs ascending by tier. Rung k merges A(k-1) + P_k.
       The top-tier member M_n does NOT rung-aggregate — it is reserved as the
       final judge. So rungs are k = 2 .. n-1 (the second-lowest through the
       second-highest tier).
    3. Return [A(n-1), P_n] so the judge fuses the cascade aggregate with the
       top-tier proposal.
    """
    # Skip members with empty API keys (warn, like expand_panel_members does
    # for the single-layer panel) so we never fire doomed HTTP calls, and so
    # tiers/progress totals are computed over active members only.
    members: list[PanelMember] = []
    for m in config.panel:
        if m.api_key and m.api_key.strip():
            members.append(m)
        else:
            logger.warning(
                "Skipping cascade panel member '%s' (model=%s): empty API key. "
                "Set the corresponding env var to enable it.",
                m.label or m.model,
                m.model,
            )
    if len(members) < 2:
        raise UpstreamError(
            "Cascade strategy requires at least 2 panel members "
            "(need a ladder), but only "
            f"{len(members)} active (after skipping members with empty API keys)."
        )
    tiers = _resolve_tiers(members)
    # Order members ascending by tier; first-listed wins ties (deterministic).
    order = sorted(range(len(members)), key=lambda i: (tiers[i], i))
    ordered_members = [members[i] for i in order]
    ordered_tiers = [tiers[i] for i in order]

    # --- Wave 1: concurrent proposals (all n members) ---
    proposal_tasks = [
        asyncio.create_task(
            run_member(m, {}, request_body, config),
            name=f"cascade-propose:{m.label or m.model}",
        )
        for m in ordered_members
    ]
    proposal_meta: dict[asyncio.Task[Any], tuple[str, str]] = {
        task: (m.label or m.model, m.model)
        for task, m in zip(proposal_tasks, ordered_members, strict=True)
    }
    await await_wave(proposal_tasks)  # waits + cancels/drains pending
    # Determine which tasks missed the panel deadline (notify via callback).
    # After _await_wave returns, every task is done (naturally or cancelled).
    await notify_deadline_failures(
        [t for t in proposal_tasks if t.cancelled()],
        proposal_meta,
    )

    # Build per-member proposal/failure maps by walking proposal_tasks in
    # ordered_members order. We do NOT use _partition_outcomes or enumerate
    # outcomes, because _await_wave omits timed-out tasks from outcomes —
    # enumerating it would shift indices and misassign proposals to the wrong
    # tiers. Instead inspect each task's final state directly.
    proposal_by_index: dict[int, MemberResponse | None] = {}
    failure_by_index: dict[int, MemberFailure | None] = {}
    failures: list[MemberFailure] = []
    for i, task in enumerate(proposal_tasks):
        label_i, model_i = proposal_meta.get(task, (task.get_name() or "unknown", "unknown"))
        if task.cancelled():
            fail = MemberFailure(label=label_i, reason="panel total timeout reached")
            failure_by_index[i] = fail
            proposal_by_index[i] = None
            failures.append(fail)
            continue
        exc = task.exception()
        if exc is not None:
            if isinstance(exc, UpstreamError):
                fail = MemberFailure(
                    label=label_i,
                    reason=str(exc),
                    status_code=exc.upstream_status_code,
                )
            else:
                fail = MemberFailure(label=label_i, reason=str(exc))
            failure_by_index[i] = fail
            proposal_by_index[i] = None
            failures.append(fail)
            continue
        result = task.result()
        if isinstance(result, MemberResponse):
            proposal_by_index[i] = result
            failure_by_index[i] = None
        elif isinstance(result, MemberFailure):
            failure_by_index[i] = result
            proposal_by_index[i] = None
            failures.append(result)
        else:
            fail = MemberFailure(label=label_i, reason=str(result))
            failure_by_index[i] = fail
            proposal_by_index[i] = None
            failures.append(fail)

    # If everything failed, surface the same error the single-layer path does.
    if not any(proposal_by_index.values()):
        parts = []
        for i in range(len(ordered_members)):
            label = ordered_members[i].label or ordered_members[i].model
            fail = failure_by_index[i]
            reason = fail.reason if fail else "unknown"
            parts.append(f"{label}: {reason}")
        reasons = "; ".join(parts)
        raise UpstreamError(f"All panel members failed: {reasons}")

    # Log proposal outcomes.
    for i in range(len(ordered_members)):
        label = ordered_members[i].label or ordered_members[i].model
        if proposal_by_index[i]:
            logger.info(
                "Cascade proposal ok: label=%s model=%s tier=%d len=%d",
                label, ordered_members[i].model, ordered_tiers[i],
                len(proposal_by_index[i].content),  # type: ignore[union-attr]
            )
        else:
            logger.warning(
                "Cascade proposal FAIL: label=%s tier=%d reason=%s",
                label, ordered_tiers[i],
                failure_by_index[i].reason if failure_by_index[i] else "unknown",
            )

    # --- Build the ladder inputs ---
    # proposals_in_order: the successful proposal content for each tier
    # (None where it failed). The ladder walks tiers 1..n-1; the top tier (n)
    # is the final judge and does not rung-aggregate.
    proposals: list[MemberResponse | None] = [
        proposal_by_index[i] for i in range(len(ordered_members))
    ]

    # Initialize the carried-forward aggregate as the first surviving proposal.
    # If P_1 failed, start at the first survivor (plan §3.4).
    aggregate: MemberResponse | None = None
    first_surviving_index = None
    for i in range(len(ordered_members) - 1):  # exclude top tier (the judge)
        if proposals[i] is not None:
            aggregate = proposals[i]
            first_surviving_index = i
            break

    # If no non-top-tier proposal survived, the top tier's proposal stands alone.
    # Return a single-response PanelResult so the judge sees 1 block (or, if the
    # top tier also failed, we've already raised above).
    if aggregate is None:
        top_proposal = proposals[-1]
        if top_proposal is None:
            # All non-top failed AND top failed — but we checked `any(...)` above,
            # so this is unreachable. Defensive.
            raise UpstreamError("All panel members failed in cascade")
        METRICS.record_panel(succeeded=1, failed=len(failures))
        return PanelResult(responses=[top_proposal], failures=failures)

    # --- Ladder: sequential rungs from (first_surviving_index + 1) to n-2 ---
    # Rung at index k aggregates {current aggregate, proposals[k]} using member
    # ordered_members[k]. We skip rung k if proposals[k] is None (carry aggregate).
    for k in range(first_surviving_index + 1, len(ordered_members) - 1):
        # Budget check: if we're out of time, jump to the final fuse.
        budget = remaining_budget()
        if budget is not None and budget <= 0:
            logger.warning(
                "Cascade: panel total_seconds budget exhausted at rung index %d; "
                "jumping to final judge fuse",
                k,
            )
            break

        proposal_k = proposals[k]
        member_k = ordered_members[k]
        label_k = member_k.label or member_k.model

        if proposal_k is None:
            # P_k failed: skip rung k, carry aggregate forward.
            logger.info(
                "Cascade rung %d skipped (proposal failed): tier=%d aggregator=%s",
                k, ordered_tiers[k], label_k,
            )
            if on_member is not None:
                await on_member(
                    label_k, member_k.model, False, "",
                    stage="cascade_rung",
                )
            continue

        # Fire the rung.
        try:
            rung_result = await _run_rung(
                request_body,
                config,
                client,
                member_k,
                aggregate,
                proposal_k,
                tier=ordered_tiers[k],
                timeout=member_timeout(),
                cancel_event=cancel_event,
            )
            aggregate = rung_result
            if on_member is not None:
                await on_member(
                    label_k, member_k.model, True, rung_result.content,
                    stage="cascade_rung",
                )
            logger.info(
                "Cascade rung %d ok: tier=%d aggregator=%s len=%d",
                k, ordered_tiers[k], label_k, len(rung_result.content),
            )
        except (UpstreamError, TimeoutError, asyncio.CancelledError) as exc:
            if isinstance(exc, asyncio.CancelledError):
                raise
            logger.warning(
                "Cascade rung %d failed: tier=%d aggregator=%s reason=%s; "
                "carrying prior aggregate forward",
                k, ordered_tiers[k], label_k, exc,
            )
            if on_member is not None:
                await on_member(
                    label_k, member_k.model, False, "",
                    stage="cascade_rung",
                )
    # --- Return [cascade aggregate, top-tier proposal] for the judge to fuse ---
    top_proposal = proposals[-1]
    # Label with the actual resolved tier range feeding the aggregate (lowest
    # through second-highest); the top tier's proposal is the separate block.
    lo_tier = ordered_tiers[0]
    hi_tier = ordered_tiers[-2]
    agg_label = (
        f"cascade(tier {lo_tier})"
        if lo_tier == hi_tier
        else f"cascade(tiers {lo_tier}..{hi_tier})"
    )
    cascade_aggregate = MemberResponse(
        label=agg_label,
        content=aggregate.content,
        model="cascade",
        usage=aggregate.usage,
    )

    if top_proposal is None:
        # Top-tier proposal failed: return just the cascade aggregate so the
        # judge sees 1 block (the judge prompt handles 1 block fine).
        METRICS.record_panel(succeeded=1, failed=len(failures))
        return PanelResult(responses=[cascade_aggregate], failures=failures)

    METRICS.record_panel(
        succeeded=len([p for p in proposals if p is not None]),
        failed=len(failures),
    )
    return PanelResult(responses=[cascade_aggregate, top_proposal], failures=failures)
