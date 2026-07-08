# Implementation Context: Parallel & Cascade Tiered Fusion

Branch: `parallel-cascade-fusion` (from clean WIP checkpoint a4299e3 on main)
Plan: `claudedocs/fusion-parallel-cascade-implementation-plan.md`
Baseline: `python -m pytest -q` → 218 passed, 1 skipped (on this branch's HEAD)

## Test command
```
python -m pytest -q
```
Console scripts are NOT on PATH. Always use `python -m pytest` / `python -m ruff check .`.

## Lint command
```
python -m ruff check .
```

## Key file map (fusion-relevant)
- `openfusion/config.py` — Pydantic config: `Strategy`, `PanelMember`, `JudgeConfig`, `OpenFusionConfig`
- `openfusion/panel.py` — `gather_panel`, `_call_member`, `expand_panel_members`, `_build_revision_messages`, TWO_LAYER branch (line 621+)
- `openfusion/synthesize.py` — `build_judge_messages` (line 125), `JUDGE_SYSTEM_PROMPT` (line 25), `_truncate_panel_responses` (line 78), `synthesize` (line 172)
- `openfusion/ranked.py` — `_original_user_text` (line 28), `build_ranking_messages` (line 33), `pick_best` (line 59)
- `openfusion/stream.py` — `gather_with_progress` (line 126), `synthesize_and_stream` (line 268)
- `openfusion/upstream.py` — `UpstreamClient`, transports
- `openfusion/server.py` — `chat_completions`, model detection (line 437: `wants_fusion`), `/v1/models` (line 314)
- `openfusion/cost.py` — `RequestPhase` enum (PASS_THROUGH, PANEL, JUDGE)
- `openfusion/overrides.py` — per-request overrides

## Phase dependencies (from plan §4)
- 0a (shared prompt builder) — prerequisite for CASCADE
- 0b (empty-content + sanitize_upstream_body) — strongly recommended before CASCADE
- 0c (tier field, from_member, resolve_strategy_config, name map) — prerequisite for PARALLEL and CASCADE
- PARALLEL depends on 0c
- CASCADE depends on 0a + 0c

## Critical design rules (from plan)
1. **No new SSE framing in cascade.py** — the final rung IS the judge synthesis, streamed via the existing `synthesize_and_stream` path.
2. **Cascade returns a 2-element PanelResult** — `[cascade(tiers 1..n-1) aggregate, top-tier proposal]` — so the judge fuses exactly 2 blocks.
3. **`if/elif` over `cfg.aggregator`**, not polymorphism (existing pattern in server.py:441-446).
4. **Tier rule**: all members set `tier`, or none do (positional = index+1). Mixed = error.
5. **Top-tier member is BOTH proposer and judge** in PARALLEL — standard MoA practice.
6. **Cascade rung semantics = merge** (confirmed): rung k aggregates {carried A(k-1), tier-k proposal P_k}.
7. **Rung failure = skip, not abort** (symmetry with panel degradation). Carry A(k-1) forward.
8. **Usage accumulation** (debate pattern, panel.py:406-411): each rung's `MemberResponse.usage` accumulates prior aggregate's usage.

## What each phase MUST NOT do
- Don't change SSE framing outside cascade's own progress events.
- Don't add polymorphism where if/elif exists.
- Don't break the 218-test baseline.
- Don't touch `auth.py`, `codex.py`, or OAuth transports — those are the user's WIP, settled.
- Don't `git add .` — stage explicit files.
