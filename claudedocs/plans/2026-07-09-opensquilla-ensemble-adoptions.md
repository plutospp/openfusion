# Opensquilla Ensemble Adoptions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Adopt the three highest-value ensembling ideas from `D:\opensquilla` into openfusion: (A) panel quorum + grace-period cancellation, (B) router-driven adaptive panel sizing, and (C) a structured per-request fusion trace.

**Architecture:** All three features extend the existing panel/stream pipeline without changing any default behavior — each is opt-in via new config fields that default to "off"/current semantics. Feature A lives in `panel.py`'s wave-await logic, Feature B in `router.py` + a 2-line `server.py` hook, Feature C in `stream.py` as a sibling of `_build_usage_payload`. The three features are independent: each task group is separately shippable and committed.

**Tech Stack:** Python 3.12+, Pydantic v2 models (`config.py`), asyncio, pytest + pytest-asyncio (`asyncio_mode = "auto"`, but existing tests use explicit `@pytest.mark.asyncio` — match that style).

**Source material (read-only reference, do not modify):**
- `D:\opensquilla\src\opensquilla\provider\ensemble.py` — quorum grace (`_run_proposers`, lines 588-647), cancel-reason task attributes (lines 696-709), `ensemble_trace`/`model_usage_breakdown` (lines 822-889, 903-937)
- `D:\opensquilla\docs\features\llm-ensemble-router-dynamic.md` — difficulty-adaptive ensemble sizing rationale

**Branch:** The branch `feature/opensquilla-adoptions` has ALREADY been created off the `parallel-cascade-fusion` tip — which is where the cascade / parallel / ranked / tier code this plan builds on actually lives (it is NOT on `main`; branching off `main` would give you a codebase missing `Strategy.PARALLEL`, `Strategy.CASCADE`, `openfusion/cascade.py`, and `resolve_strategy_config`). Do NOT run `git checkout` or switch branches — you are already on the correct branch. Start directly at Task 1.

**Run all tests before starting** to establish a green baseline:

```bash
python -m pytest tests/ -x -q
```

---

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `openfusion/config.py` | Modify | Add `QuorumConfig`, `TraceConfig` models; add `adaptive_panel` + `balanced_panel_members` to `RouterConfig`; add `quorum`/`trace` fields to `OpenFusionConfig` |
| `openfusion/panel.py` | Modify | Quorum-aware `_await_wave`; cancel-reason plumbing in `_partition_outcomes`; `elapsed_ms` on `MemberResponse`/`MemberFailure` |
| `openfusion/router.py` | Modify | `adaptive_panel_size()` + `apply_adaptive_panel()` |
| `openfusion/server.py` | Modify | Call `apply_adaptive_panel` on the FUSE branch |
| `openfusion/stream.py` | Modify | `build_trace_payload()`; wire into 3 streaming + 3 buffered paths |
| `tests/conftest.py` | Modify | Shared `FakeClient` test double |
| `tests/test_config.py` | Modify | Config model tests for new fields |
| `tests/test_quorum.py` | Create | Quorum/grace behavior through `gather_panel` |
| `tests/test_router.py` | Modify | Adaptive-sizing unit tests |
| `tests/test_trace.py` | Create | `elapsed_ms` + trace payload + buffered-path integration |

---

# Feature A — Panel quorum + grace cancellation

**What:** When `quorum.min_members` members have *succeeded*, give the stragglers `quorum.grace_seconds` to finish, then cancel them and record them as failures with a distinct reason. Today one slow member drags the whole wave until `member_seconds`/`total_seconds`. Adopted from opensquilla's `min_successful_proposers` + `quorum_grace_seconds` (see `_run_proposers` in their `ensemble.py`).

**Scope guard:** Applies ONLY to the standard single-layer wave in `gather_panel` (strategies PANEL / SELF_FUSION / PARALLEL / DEBATE's first round). The two-layer and cascade paths call `_await_wave` with defaults and are unchanged — cascade's ladder is positional and two-layer's L1 packet wants every 1M-context answer. Quorum is purely a latency optimization: it never changes the "all members failed" error semantics.

### Task 1: `QuorumConfig` model

**Files:**
- Modify: `openfusion/config.py` (add class after `LimitsConfig`, ~line 305; add field to `OpenFusionConfig` after `limits`, ~line 405)
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_config.py` (it already imports `OpenFusionConfig`; add the import if the file uses only submodel imports):

```python
def test_quorum_defaults_disabled() -> None:
    cfg = OpenFusionConfig()
    assert cfg.quorum.min_members == 0
    assert cfg.quorum.grace_seconds == 0.0


def test_quorum_parses_from_dict() -> None:
    cfg = OpenFusionConfig.model_validate(
        {"quorum": {"min_members": 2, "grace_seconds": 5.0}}
    )
    assert cfg.quorum.min_members == 2
    assert cfg.quorum.grace_seconds == 5.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_config.py -k quorum -v`
Expected: FAIL — `AttributeError: 'OpenFusionConfig' object has no attribute 'quorum'`

- [ ] **Step 3: Add the config model**

In `openfusion/config.py`, insert after the `LimitsConfig` class:

```python
class QuorumConfig(BaseModel):
    """Early-exit for the single-layer panel wave (adopted from opensquilla).

    When ``min_members`` > 0 and that many members have succeeded, the
    remaining members get ``grace_seconds`` to finish before being cancelled
    and recorded as failures. 0 disables quorum (wait for every member — the
    default, preserving existing behavior). Purely a latency optimization:
    the all-members-failed error path is unchanged. Ignored by the two-layer
    and cascade strategies, whose stage semantics need every member.
    """

    min_members: int = Field(default=0, ge=0)
    grace_seconds: float = Field(default=0.0, ge=0.0)
```

In `OpenFusionConfig`, add directly after the `limits` field:

```python
    quorum: QuorumConfig = Field(default_factory=QuorumConfig)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_config.py -v`
Expected: PASS (all — including pre-existing tests)

- [ ] **Step 5: Commit**

```bash
git add openfusion/config.py tests/test_config.py
git commit -m "feat(quorum): QuorumConfig model with min_members + grace_seconds

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 2: Quorum-aware wave in `gather_panel`

**Files:**
- Modify: `openfusion/panel.py` (module-level helper; `_await_wave` closure ~line 489; `_partition_outcomes` ~line 588; standard-path call site ~line 1030)
- Modify: `tests/conftest.py` (shared `FakeClient`)
- Test: `tests/test_quorum.py` (create)

- [ ] **Step 1: Add the shared `FakeClient` test double to `tests/conftest.py`**

Append to `tests/conftest.py` (plain class, not a fixture — tests import it with `from conftest import FakeClient`, which works because pytest puts `tests/` on `sys.path` when there is no `__init__.py`):

```python
class FakeClient:
    """Duck-typed UpstreamClient: per-model artificial delay, canned answer.

    Used by tests that drive gather_panel/stream paths directly without HTTP.
    """

    def __init__(self, delays: dict[str, float] | None = None) -> None:
        self.delays = delays or {}
        self.calls: list[str] = []

    async def chat_completion(self, member, body, *, stream=False, timeout=None, phase=None):
        import asyncio as _asyncio

        self.calls.append(member.model)
        await _asyncio.sleep(self.delays.get(member.model, 0.0))
        return {
            "choices": [{"message": {"content": f"answer from {member.model}"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
```

- [ ] **Step 2: Write the failing tests**

Create `tests/test_quorum.py`:

```python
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
```

- [ ] **Step 3: Run tests to verify the right ones fail**

Run: `python -m pytest tests/test_quorum.py -v`
Expected: `test_quorum_cancels_stragglers` FAILS (waits ~30s or hits member timeout — the wave has no quorum logic yet). The other three PASS (they assert existing behavior). If the 30s wait is annoying, trust the failure and move on.

- [ ] **Step 4: Add the success-counting helper to `panel.py`**

Insert at module level in `openfusion/panel.py`, after the `PanelResult` class:

```python
def _count_successes(done: set["asyncio.Task[Any]"]) -> int:
    """Count wave tasks that finished with a successful MemberResponse."""
    count = 0
    for task in done:
        if task.cancelled() or task.exception() is not None:
            continue
        if isinstance(task.result(), MemberResponse):
            count += 1
    return count
```

- [ ] **Step 5: Replace `_await_wave` inside `gather_panel`**

Replace the entire `_await_wave` closure (currently `panel.py` ~lines 489-560) with the version below. The docstring keeps its original paragraphs; only the signature, the wait section, and one new paragraph change. The tail (cancel-pending / drain / rebuild-ordered-lists) is byte-for-byte the existing code.

```python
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
        `_openfusion_cancel_reason` task attribute — the same pattern
        opensquilla uses for its ensemble quorum grace). Failures never count
        toward quorum, so an unreachable quorum degrades to waiting for all.

        If gather_panel itself is cancelled (e.g. client disconnect), all
        spawned member tasks are cancelled and drained before the
        CancelledError propagates — otherwise in-flight HTTP retries keep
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
        # alone — they may carry real outcomes.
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
```

- [ ] **Step 6: Read the cancel reason in `_partition_outcomes`**

In `_partition_outcomes` (panel.py ~line 605), replace the pending-task failure block:

```python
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
```

- [ ] **Step 7: Wire the config at the standard single-layer call site**

In `gather_panel`'s standard flow (panel.py ~line 1030), replace `outcomes, pending = await _await_wave(tasks)` with:

```python
    quorum = config.quorum.min_members if config.quorum.min_members > 0 else None
    outcomes, pending = await _await_wave(
        tasks, quorum=quorum, grace_seconds=config.quorum.grace_seconds
    )
```

Do NOT change the two-layer (`_await_wave(l1_tasks)` / `_await_wave(l2_tasks)`) or cascade (`await_wave(proposal_tasks)`) call sites — defaults keep them quorum-free.

- [ ] **Step 8: Run the new tests, then the full suite**

Run: `python -m pytest tests/test_quorum.py -v`
Expected: 4 PASS, `test_quorum_cancels_stragglers` finishes in well under 5s.

Run: `python -m pytest tests/ -x -q`
Expected: PASS (no regressions — pay attention to `test_panel.py`, `test_cascade.py`, `test_parallel.py`, `test_debate.py`).

- [ ] **Step 9: Commit**

```bash
git add openfusion/panel.py tests/test_quorum.py tests/conftest.py
git commit -m "feat(quorum): early-exit panel wave with grace-period straggler cancel

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

# Feature B — Router-driven adaptive panel sizing

**What:** Opensquilla's router scales ensemble size with the routed difficulty of each turn (its tier ladder: c0 = solo, c3 = full fan-out). Openfusion's router is currently binary (FUSE/SOLO). This feature adds a middle band: on FUSE, non-STRONG prompts run a reduced panel (`balanced_panel_members`, first-listed members win — config order = operator preference), STRONG prompts keep the full panel. Off by default; only `Strategy.PANEL` is trimmed (self-fusion expands one member; two-layer/cascade/parallel stage semantics need their full rosters).

### Task 3: `adaptive_panel_size` + `apply_adaptive_panel` in `router.py`

**Files:**
- Modify: `openfusion/config.py` (`RouterConfig`, ~line 287)
- Modify: `openfusion/router.py`
- Test: `tests/test_router.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_router.py`. It already imports `OpenFusionConfig`, `PanelMember`, `RouterConfig`, `Strategy`; extend the `openfusion.router` import with `adaptive_panel_size, apply_adaptive_panel`.

```python
# ~360 chars, >=200 and <600, contains no _STRONG_KEYWORDS and no code block,
# so prompt_tier() classifies it BALANCED.
_BALANCED_PROMPT = "please tell me about the history of tea and how it spread. " * 6


def _adaptive_cfg(n_members: int = 4) -> OpenFusionConfig:
    return OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[
            PanelMember(
                base_url="https://mock.upstream/v1",
                api_key="k",
                model=f"m{i}",
                label=f"m{i}",
            )
            for i in range(n_members)
        ],
        router=RouterConfig(enabled=True, adaptive_panel=True, balanced_panel_members=2),
    )


def test_adaptive_size_disabled_returns_full_panel() -> None:
    cfg = RouterConfig(enabled=True)  # adaptive_panel defaults to False
    assert adaptive_panel_size(_body(_BALANCED_PROMPT), cfg, 4) == 4


def test_adaptive_size_caps_balanced_prompts() -> None:
    cfg = RouterConfig(enabled=True, adaptive_panel=True, balanced_panel_members=2)
    assert adaptive_panel_size(_body(_BALANCED_PROMPT), cfg, 4) == 2


def test_adaptive_size_keeps_full_panel_for_strong_prompts() -> None:
    cfg = RouterConfig(enabled=True, adaptive_panel=True, balanced_panel_members=2)
    assert adaptive_panel_size(_body("analyze the trade-offs " + "x " * 300), cfg, 4) == 4


def test_apply_adaptive_panel_trims_in_config_order() -> None:
    cfg = _adaptive_cfg()
    trimmed = apply_adaptive_panel(_body(_BALANCED_PROMPT), cfg)
    assert [m.model for m in trimmed.panel] == ["m0", "m1"]
    assert len(cfg.panel) == 4  # original config object untouched


def test_apply_adaptive_panel_ignores_non_panel_strategies() -> None:
    cfg = _adaptive_cfg().model_copy(update={"strategy": Strategy.SELF_FUSION})
    assert apply_adaptive_panel(_body(_BALANCED_PROMPT), cfg) is cfg


def test_apply_adaptive_panel_noop_when_disabled() -> None:
    cfg = _adaptive_cfg()
    cfg = cfg.model_copy(update={"router": RouterConfig(enabled=True)})
    assert apply_adaptive_panel(_body(_BALANCED_PROMPT), cfg) is cfg
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_router.py -k adaptive -v`
Expected: FAIL — `ImportError: cannot import name 'adaptive_panel_size'`

- [ ] **Step 3: Add the config fields**

In `openfusion/config.py`, append to `RouterConfig` (after `route_models`):

```python
    # Adaptive panel sizing (adopted from opensquilla's difficulty-scaled
    # router_dynamic ensemble): when a request is routed FUSE, prompts below
    # STRONG tier run a reduced panel of the first `balanced_panel_members`
    # configured members (config order = operator preference). STRONG-tier
    # prompts always get the full panel. Only applies to Strategy.PANEL.
    adaptive_panel: bool = False
    balanced_panel_members: int = Field(default=2, ge=1)
```

- [ ] **Step 4: Implement the two functions in `router.py`**

Update the config import at the top of `openfusion/router.py`:

```python
from openfusion.config import (
    OpenFusionConfig,
    RouteModel,
    RouterConfig,
    RouterMode,
    Strategy,
    Tier,
)
```

Append at the end of `openfusion/router.py`:

```python
def adaptive_panel_size(
    body: dict[str, Any], config: RouterConfig, total_members: int
) -> int:
    """How many panel members a FUSE-routed request should run.

    STRONG-tier prompts keep the full panel; everything else is capped at
    ``balanced_panel_members``. This is opensquilla's idea of scaling
    ensemble size with routed difficulty, reusing the existing prompt_tier()
    signals instead of an ML router.
    """
    if not config.adaptive_panel:
        return total_members
    if prompt_tier(_user_text(body)) == Tier.STRONG:
        return total_members
    return min(config.balanced_panel_members, total_members)


def apply_adaptive_panel(
    body: dict[str, Any], cfg: OpenFusionConfig
) -> OpenFusionConfig:
    """Return cfg with the panel trimmed for this prompt, or cfg unchanged.

    Only Strategy.PANEL is trimmed: self-fusion expands a single member,
    two-layer has layer semantics, and parallel/cascade derive the judge from
    the tier ladder — trimming those would change their meaning, not just
    their cost.
    """
    if not (cfg.router.enabled and cfg.router.adaptive_panel):
        return cfg
    if cfg.strategy != Strategy.PANEL:
        return cfg
    size = adaptive_panel_size(body, cfg.router, len(cfg.panel))
    if size >= len(cfg.panel):
        return cfg
    return cfg.model_copy(update={"panel": cfg.panel[:size]})
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_router.py -v`
Expected: PASS (all, including pre-existing router tests)

- [ ] **Step 6: Commit**

```bash
git add openfusion/config.py openfusion/router.py tests/test_router.py
git commit -m "feat(router): adaptive panel sizing for FUSE-routed prompts

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 4: Wire adaptive sizing into `server.py`

**Files:**
- Modify: `openfusion/server.py` (~line 482, the router-decision block; plus the `openfusion.router` import at ~line 54)

- [ ] **Step 1: Extend the import**

In `openfusion/server.py` change:

```python
from openfusion.router import RouteDecision, route_request
```

to:

```python
from openfusion.router import RouteDecision, apply_adaptive_panel, route_request
```

- [ ] **Step 2: Hook the FUSE branch**

The current block (server.py ~lines 482-486):

```python
            elif wants_fusion and cfg.router.enabled:
                decision, route_model = await route_request(body, cfg.router, client)
                if decision == RouteDecision.SOLO:
                    wants_fusion = False
                    routed = _routed_pass_through(cfg, route_model)
```

becomes:

```python
            elif wants_fusion and cfg.router.enabled:
                decision, route_model = await route_request(body, cfg.router, client)
                if decision == RouteDecision.SOLO:
                    wants_fusion = False
                    routed = _routed_pass_through(cfg, route_model)
                else:
                    cfg = apply_adaptive_panel(body, cfg)
```

Note: this runs after `resolve_strategy_config` (line ~466), which only validates/derives for PARALLEL/CASCADE — strategies `apply_adaptive_panel` explicitly ignores, so ordering is safe.

- [ ] **Step 3: Run the full suite as regression**

Run: `python -m pytest tests/test_router.py tests/test_server_openfusion_passthrough.py tests/test_server_pass_through.py tests/test_integration.py -v`
Expected: PASS. The wiring is exercised by every existing FUSE-path server test (all of which have `adaptive_panel=False`, proving the default is a no-op).

Run: `python -m pytest tests/ -x -q`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add openfusion/server.py
git commit -m "feat(router): apply adaptive panel trim on the FUSE branch

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

# Feature C — Structured fusion trace

**What:** Opensquilla attaches an `ensemble_trace` + per-role `model_usage_breakdown` to every ensemble turn. Openfusion currently exposes only aggregate usage. This feature adds an opt-in `fusion_trace`: per-member outcome (label, model, ok, chars, latency, usage), failure reasons, judge usage, and the vote/ranked selection metadata. Streaming responses emit it as an SSE `trace` event (sibling of the existing `analysis`/`usage` events); non-streaming responses carry it as a `fusion_trace` key.

### Task 5: Record `elapsed_ms` per member

**Files:**
- Modify: `openfusion/panel.py` (`MemberResponse` ~line 56, `MemberFailure` ~line 65, `run_member` closure ~line 430)
- Test: `tests/test_trace.py` (create)

- [ ] **Step 1: Write the failing test**

Create `tests/test_trace.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_trace.py -v`
Expected: FAIL — `AttributeError: 'MemberResponse' object has no attribute 'elapsed_ms'`

- [ ] **Step 3: Add the fields and record the timing**

In `openfusion/panel.py`, add `elapsed_ms` to both dataclasses:

```python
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
```

In the `run_member` closure inside `gather_panel` (~line 430), record wall time around the call. Full replacement:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_trace.py tests/test_panel.py tests/test_cascade.py -v`
Expected: PASS (cascade's `_run_rung` rebuilds `MemberResponse` positionally with keywords — the new optional field defaults to `None` there, which is fine).

- [ ] **Step 5: Commit**

```bash
git add openfusion/panel.py tests/test_trace.py
git commit -m "feat(trace): record per-member elapsed_ms on panel outcomes

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 6: `TraceConfig` + `build_trace_payload`

**Files:**
- Modify: `openfusion/config.py` (add class after `AnalysisConfig`, ~line 336; field on `OpenFusionConfig` after `analysis`)
- Modify: `openfusion/stream.py` (new function after `_build_usage_payload`, ~line 519)
- Test: `tests/test_trace.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_trace.py`. First extend the file's imports: add `TraceConfig` to the `openfusion.config` import and change the `openfusion.panel` import to `from openfusion.panel import MemberFailure, MemberResponse, PanelResult, gather_panel`. Then add:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_trace.py -v`
Expected: FAIL — `ImportError: cannot import name 'TraceConfig'`

- [ ] **Step 3: Add `TraceConfig` to `config.py`**

Insert after `AnalysisConfig`:

```python
class TraceConfig(BaseModel):
    """Structured per-request fusion trace (adopted from opensquilla's
    ensemble_trace / model_usage_breakdown).

    When enabled, streaming responses emit an SSE ``trace`` event and
    non-streaming responses carry a ``fusion_trace`` key: per-member outcome,
    latency, usage, failure reasons, judge usage, and (vote/ranked) selection
    metadata. ``include_content`` additionally embeds each member's truncated
    answer text — off by default because it can be large.
    """

    emit: bool = False
    include_content: bool = False
    content_max_chars: int = Field(default=2000, ge=1)
```

Add to `OpenFusionConfig`, directly after the `analysis` field:

```python
    trace: TraceConfig = Field(default_factory=TraceConfig)
```

- [ ] **Step 4: Add `build_trace_payload` to `stream.py`**

Insert after `_build_usage_payload` (~line 519):

```python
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_trace.py tests/test_config.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add openfusion/config.py openfusion/stream.py tests/test_trace.py
git commit -m "feat(trace): TraceConfig + build_trace_payload

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 7: Emit the trace on all six response paths

**Files:**
- Modify: `openfusion/stream.py` — `synthesize_and_stream` (~line 479), `vote_and_stream` (~line 586), `buffer_vote` (~line 601), `buffer_synthesis` (~line 684), `ranked_and_stream` (~line 752), `buffer_ranked` (~line 766)
- Test: `tests/test_trace.py`

- [ ] **Step 1: Write the failing integration test**

Append to `tests/test_trace.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_trace.py -k buffer_vote -v`
Expected: FAIL — `KeyError: 'fusion_trace'`

- [ ] **Step 3: Wire the six call sites**

All six changes call `build_trace_payload` with what each path already has in hand.

**`synthesize_and_stream`** — after the `analysis` block (~line 482), before the `usage` event:

```python
    trace = build_trace_payload(panel, judge_usage, config)
    if trace:
        yield _sse_line("trace", json.dumps(trace))
```

**`vote_and_stream`** — before the `usage` event (~line 587); `vote_meta` is already in scope:

```python
    trace = build_trace_payload(panel, None, config, selection=vote_meta)
    if trace:
        yield _sse_line("trace", json.dumps(trace))
```

**`ranked_and_stream`** — before the `usage` event (~line 753); `meta` is already in scope:

```python
    trace = build_trace_payload(panel, None, config, selection=meta)
    if trace:
        yield _sse_line("trace", json.dumps(trace))
```

**`buffer_synthesis`** — after the `usage` attachment (~line 685):

```python
    trace = build_trace_payload(panel, judge_usage, config)
    if trace:
        response["fusion_trace"] = trace
```

**`buffer_vote`** — change `content, _ = majority_vote(panel)` to `content, vote_meta = majority_vote(panel)`, then after the `usage` attachment:

```python
    trace = build_trace_payload(panel, None, config, selection=vote_meta)
    if trace:
        response["fusion_trace"] = trace
```

**`buffer_ranked`** — change `content, _ = await pick_best(...)` to `content, meta = await pick_best(...)`, then after the `usage` attachment:

```python
    trace = build_trace_payload(panel, None, config, selection=meta)
    if trace:
        response["fusion_trace"] = trace
```

- [ ] **Step 4: Run the new tests, then the full suite**

Run: `python -m pytest tests/test_trace.py -v`
Expected: PASS

Run: `python -m pytest tests/ -x -q`
Expected: PASS (watch `test_stream.py`, `test_vote.py`, `test_ranked.py`, `test_synthesize.py` — trace defaults off, so nothing should change).

- [ ] **Step 5: Commit**

```bash
git add openfusion/stream.py tests/test_trace.py
git commit -m "feat(trace): emit fusion_trace on streaming + buffered response paths

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

## Final verification

- [x] Full suite: `python -m pytest tests/ -q` — all green (327 passed, 1 skipped; verified in review 2026-07-09).
- [x] Grep for leftovers: no `TODO`/`FIXME` introduced by these tasks.
- [x] Defaults audit: `OpenFusionConfig()` round-trips with `quorum.min_members == 0`, `router.adaptive_panel is False`, `trace.emit is False` — a config file from before this branch behaves identically (covered by test_quorum_defaults_disabled, test_adaptive_size_disabled_returns_full_panel, test_trace_disabled_returns_none).

## Explicitly out of scope (YAGNI)

- Quorum for two-layer/cascade waves (stage semantics need full rosters).
- Heartbeat/keep-alive SSE events (openfusion already emits per-member `progress` events).
- ML-based tier routing (opensquilla's LightGBM SquillaRouter) — `prompt_tier()` heuristics are the v1 difficulty signal.
- Trace metrics in Prometheus (`metrics.py`) — the trace is per-request; aggregate counters already exist.
- README/example-YAML documentation — do as a follow-up once the API is settled.
