# Implementation Plan: Parallel and Cascade Tiered Fusion

**Date**: 2026-07-07
**Status**: Plan only — no code changes applied
**Prereq reading**: `docs/FUSION-REVIEW.md` (2026-07-07) — several findings there are load-bearing
dependencies for this work (F1/F2 shared prompt builder, F7 empty-content handling, F13 body
sanitization).

---

## 0. The two strategies in one picture

Given panel members tiered low → high (`M1 … Mn`):

```
PARALLEL                              CASCADE
                                      Wave 1 (concurrent, independent):
M1 ──┐                                  M1 → P1   M2 → P2   …   Mn → Pn
M2 ──┤  all propose concurrently      Ladder (sequential, ascending):
…    ├──────────► Judge = Mn            A1 = P1
Mn ──┘   (streams final answer)         A2 = M2.aggregate(A1, P2)
                                        A3 = M3.aggregate(A2, P3)
                                        …
                                        final = Mn.aggregate(A(n-1), Pn)  ← judge path, streams
```

- **Parallel** = the existing `PANEL` strategy + `JUDGE` aggregator, with the judge
  **auto-derived from the highest-tier panel member**. Nearly free: fan-out, degradation,
  timeouts, streaming, usage accounting are all inherited unchanged.
- **Cascade** = a new sequential aggregation ladder. All proposals still run as one concurrent
  wave (they depend only on the user request, so laddering the *proposals* would add latency
  without adding independence); only the aggregations are sequential, ascending by tier. The
  **final rung is executed through the existing judge/synthesize streaming path** — the same seam
  `TWO_LAYER` already uses (panel result in, judge streams the last fuse out) — so SSE streaming,
  analysis events, tool-call extraction, and usage framing all come for free.
- With n = 2, cascade degenerates to exactly parallel-of-two. Sanity anchor for tests.

**Semantics (confirmed 2026-07-07)**: for tiers (0, 1, 2, 3) — (P₀, P₁) aggregated by tier 1 → A₁;
then (A₁, P₂) aggregated by tier 2 → A₂; then (A₂, P₃) aggregated by tier 3 → final. At rung k ≥ 2
the lower input is the **carried-forward aggregate**, not tier k−1's raw proposal ("use this
result as proposal"). Each middle tier serves double duty (proposes once at rung k, aggregates
once at rung k); tier 0 only proposes; the top tier proposes and performs the final aggregation.
A pure refinement ladder (rung k improves A(k−1) without its own proposal) remains a future
`cascade_mode: merge | refine` knob; `merge` is the confirmed default.

---

## 1. Shared groundwork (Phase 0)

### 1.1 Tier model on `PanelMember`

- Add `tier: int | None = Field(default=None, ge=1, le=10)` to `PanelMember` (config.py).
- **Retire the dead `layer` field** (config.py:113) — it is read nowhere (FUSION-REVIEW 4.10);
  `tier` replaces its intent. One release note line; no back-compat needed since nothing consumes it.
- Resolution rule (`effective_tier(member, index)`):
  - If **any** member in the panel sets `tier`, **all** must (pydantic model-level validation on
    `OpenFusionConfig`; clear error otherwise). Mixed explicit/positional is a foot-gun.
  - If none set it, list position is the tier: the config contract is "list of models of tiers
    from low to high", so `tier = index + 1`.
  - Ties on the top tier: first-listed wins (deterministic, documented).

### 1.2 `JudgeConfig.from_member()`

The inverse of the existing `JudgeConfig.as_member()` (config.py:160-168):

```python
@classmethod
def from_member(cls, member: PanelMember, *, max_panel_tokens: int = 120_000) -> "JudgeConfig":
    transport = _AUTH_TO_TRANSPORT.get(member.auth_type, JudgeTransport.CHAT_COMPLETIONS)
    return cls(base_url=member.base_url, api_key=member.api_key,
               model=member.model, transport=transport, max_panel_tokens=max_panel_tokens)
```

Known limitation to document: `JudgeConfig` has no `extra_body`/`max_input_tokens`, so a member
whose upstream needs `extra_body` quirks loses them when promoted to judge. Acceptable v1; noted
for a later `JudgeConfig.extra_body` addition.

### 1.3 Strategy resolution hook

One function, one call site — `resolve_strategy_config(cfg) -> OpenFusionConfig` in config.py,
invoked in `server.py:chat_completions` right after overrides/`fill_missing_keys`:

- `strategy in (PARALLEL, CASCADE)` and `judge is None` → derive judge from the highest-tier
  member via 1.1 + 1.2. An explicitly configured `judge` always wins (lets a deployment aggregate
  with a model that isn't on the panel).
- Centralize the fusion-model-name map while here (fixes FUSION-REVIEW 4.10 hardcoding):

```python
FUSION_MODEL_STRATEGIES = {
    "OpenFusion 1M MoA": Strategy.TWO_LAYER,
    "OpenFusion Parallel": Strategy.PARALLEL,
    "OpenFusion Cascade": Strategy.CASCADE,
}
```

`server.py` model detection and `/v1/models` both read from this map instead of scattered string
literals.

### 1.4 Prerequisite fixes from FUSION-REVIEW.md

Build order matters — these should land **before** cascade so it is built on the fixed
foundations rather than inheriting the bugs into a fourth prompt builder:

| Prereq | Why it blocks this work |
|--------|------------------------|
| F1/F2 shared prompt builder (`render_transcript` + system-prompt block) | Cascade adds *another* prompt builder (rung prompt). Without the shared helper, the system-prompt blindness and repr-garbage bugs get a fifth copy. |
| F7 empty content → `MemberFailure` | A blank proposal entering the ladder poisons every rung above it. |
| F13 `sanitize_upstream_body()` | Rung calls are yet another call site needing the `stream_options`/`store`/`max_tokens` hygiene. |

F1/F2 is the hard requirement; F7/F13 are strongly recommended to land first but can be tolerated.

---

## 2. Parallel fusion (`Strategy.PARALLEL`)

### 2.1 Semantics

- All n members (including the top-tier one) propose concurrently on the original request.
- Judge = highest-tier member (auto, per 1.3). The top model is both proposer and aggregator —
  intentional and consistent with the request ("use the list of models as proposers and use the
  highest tier model as aggregator"); the judge seeing its own proposal among the N is standard
  MoA practice.
- Everything else — graceful degradation, panel deadline, debate-off, streaming, analysis,
  tool-call handling, usage events — is the existing PANEL+JUDGE path, untouched.

### 2.2 Code changes

| File | Change |
|------|--------|
| `config.py` | `Strategy.PARALLEL`; `tier` field + validation (1.1); `from_member` (1.2); `resolve_strategy_config` (1.3); name map (1.3) |
| `panel.py` | `expand_panel_members`: treat `PARALLEL` identically to `PANEL` (one branch condition) |
| `server.py` | Call `resolve_strategy_config`; replace hardcoded name checks with the map |
| `overrides.py` | Allow `strategy: parallel` in per-request overrides (mirrors existing PANEL handling) |
| `examples/` | `parallel.yaml.example` with a 3-tier OpenRouter panel |

### 2.3 Config sketch

```yaml
strategy: parallel
panel:                       # low → high; positional tiers
  - {base_url: ..., api_key: ${OPENROUTER_API_KEY}, model: openai/gpt-4o-mini}
  - {base_url: ..., api_key: ${OPENROUTER_API_KEY}, model: deepseek/deepseek-v4-pro}
  - {base_url: ..., api_key: ${OPENROUTER_API_KEY}, model: anthropic/claude-sonnet-4}
# judge omitted → auto-derived: claude-sonnet-4 (highest tier)
```

### 2.4 Tests

- Tier resolution: positional, explicit, mixed-rejection, top-tie → first wins.
- Auto-judge derivation incl. each `AuthType` → `JudgeTransport` mapping.
- Explicit `judge` beats auto-derivation.
- End-to-end respx: 3 members answer, judge (== member 3's model) receives all 3 labeled blocks,
  streams final answer; degradation with 1 member failing.

**Effort**: ~0.5 day including tests (post-groundwork).

---

## 3. Cascade fusion (`Strategy.CASCADE`)

### 3.1 Dataflow

```
gather_panel(strategy=CASCADE)                              stream.py (unchanged)
  └─ cascade.run_cascade():
       1. proposal wave: reuse single-layer fan-out         progress: panel_member × n
          → P1..Pn  (concurrent, independent, degraded)
       2. ladder: for k = 2..n-1 (sequential):              progress: cascade_rung × (n-2)
            A_k = rung_call(M_k, A_{k-1}, P_k)
       3. return PanelResult(responses=[
            MemberResponse(label="cascade(tiers 1..n-1)", content=A_{n-1}, usage=cumulative),
            MemberResponse(label=M_n.label, content=P_n),
          ], failures=...)
  └─ synthesize(): judge = M_n fuses the two blocks         ← streams; analysis/tool-calls free
```

The final rung **is** the judge synthesis — no special-casing in stream.py, no second streaming
path, and the client-visible contract (SSE chunks, `progress`, `analysis`, `usage`, `[DONE]`) is
byte-compatible with the other strategies.

### 3.2 New module: `openfusion/cascade.py`

panel.py is already 1,000+ lines with TWO_LAYER inlined (a reviewed pain point) — cascade gets its
own module. `gather_panel` dispatches with one branch (mirroring the TWO_LAYER branch at
panel.py:621):

```python
if config.strategy == Strategy.CASCADE:
    return await run_cascade(request_body, config, client,
                             cancel_event=cancel, on_member=on_member,
                             remaining_budget=_remaining_budget, member_timeout=_member_timeout_for_wave)
```

`ARCHITECTURE.md` gets a row: `cascade.py` — "sequential tier-ladder aggregation; must NOT do SSE
framing or judge prompt content for the final rung."

### 3.3 Rung mechanics

- **Call plumbing**: reuse `_call_member` (429 retry with backoff, per-call timeout,
  `cancel_event` checks — all free). Rung phase string `"cascade"` for logs/metrics (precedent:
  the compressor's raw `"compressor"` phase, panel.py:816); optionally promote both to
  `RequestPhase` members.
- **Body**: built fresh per rung — strip client `tools`/`tool_choice` (synthesis-only, exactly as
  the L2 packet does, panel.py:933-936), apply `cost_controls.panel_max_tokens`, run through
  `sanitize_upstream_body`.
- **Rung prompt** (uses the F1/F2 shared builder for the request context):

```
system: You are consolidating two candidate answers to the same user request: a consolidated
        answer produced by earlier models, and a fresh independent answer. Merge them into the
        single best answer — keep what is correct, fix what is wrong, drop redundancy. Honor the
        original system instructions and the user's format exactly. Do not mention the process.
user:   [Original system instructions block]        ← shared builder
        [Role-labeled conversation transcript]      ← shared builder
        ### Consolidated answer (tiers 1..k-1)
        {A_{k-1}}
        ### {member.label} answer (tier k)
        {P_k}
```

- **Truncation**: rung inputs capped with the same `_truncate_panel_responses` logic (longest
  block halved first) against the rung member's `max_input_tokens` (or the fallback context
  budget), so a verbose low tier cannot starve the transcript.

### 3.4 Failure handling (graceful degradation ladder)

| Failure | Behavior |
|---------|----------|
| Proposal P_k failed (wave 1) | Skip rung k entirely: A_k = A_{k-1}. Log + `progress {stage: cascade_rung, ok: false}`. |
| Rung aggregation call by M_k failed (post-retries) | Same: carry A_{k-1} forward, log, progress event. |
| P_1 failed | Start ladder at first surviving tier: A = first surviving proposal. |
| Top-tier M_n proposal failed | Final judge fuse runs with only the cascade block (judge prompt handles 1 block fine). |
| Top-tier M_n unusable as judge (auth/config) | Fall back to next-highest surviving tier as final judge — same mechanism as the FUSION-REVIEW F8 judge-fallback chain; implement together. |
| All proposals failed | `UpstreamError` (same contract as the existing all-members-failed panel error). |
| `total_seconds` budget exhausted mid-ladder at rung k | Skip remaining intermediate rungs; jump straight to the final judge fuse of (A_k, P_n). Degraded but complete beats an error at minute 49. |

### 3.5 Usage accounting

Reuse the debate pattern (panel.py:406-411): each rung's `MemberResponse.usage` accumulates the
previous aggregate's usage, so the `A_{n-1}` entry handed to the judge carries the cumulative
prompt/completion/cost of all proposals-consumed-so-far and rungs. `PanelResult.usage_total` and
`_build_usage_payload` then stay correct with **zero changes** in stream.py. The per-member
breakdown in the `usage` SSE event additionally gets rung entries labeled `cascade-rung-{k}` so
operators can see where the money went.

### 3.6 Progress events

- Wave 1 reuses the existing `on_member` per-proposal events.
- New `progress` stage per rung: `{"stage": "cascade_rung", "tier": k, "aggregator": model,
  "ok": bool, "completed": k-1, "total": n-1}`.
- Fix `gather_with_progress`'s member count to be strategy-aware while here (this is
  FUSION-REVIEW 4.11 — its two-layer count is already wrong; do both in one change).

### 3.7 Validation rules (config load time)

- `cascade` requires ≥ 2 panel members (n=1 has no ladder — hard error, consistent with
  two-layer's strictness).
- `cascade` requires `aggregator: judge` (`vote`/`ranked` have no meaning for the final rung —
  hard error with a message).
- Tier rule from 1.1 (all-explicit or all-positional).

### 3.8 Interactions with existing features

| Feature | Interaction |
|---------|-------------|
| Response cache | `cache_key` already includes `strategy` + ordered panel models — correct as-is. |
| Router | Orthogonal: router decides fuse-vs-solo before strategy runs. No change. |
| Debate | Mutually exclusive with cascade (strategy enum). |
| Self-fusion | Not composable v1; document. |
| Web tools | Proposal wave keeps `apply_web_tools` (members research independently); rungs and final judge follow `tools.apply_to_judge`. |
| Prompt cache breakpoints | Proposal wave only (shared prefix exists there); rung prompts are unique per rung — skip marking. |
| Per-request overrides | `openfusion.strategy: cascade` + `openfusion.panel: [...]` (ordered = tiers) supported; guarded by `allow_request_overrides` as today. |

### 3.9 Cost / latency envelope (document in README/examples)

- Parallel: `n + 1` calls; wall clock ≈ slowest proposer + judge stream.
- Cascade: `2n − 1` calls; wall clock ≈ slowest proposer + Σ(n−2 rung calls) + judge stream —
  **linear in tier count**. Recommend n ≤ 4 and position cascade for quality-critical,
  latency-tolerant use. Rung outputs are bounded by `panel_max_tokens`, which bounds each
  subsequent rung's input growth.

### 3.10 Tests

- **Unit (cascade.py, respx)**: rung ordering — assert upstream call sequence is
  [n concurrent proposals] then rungs ascending by tier, each rung prompt containing exactly the
  prior aggregate + that tier's proposal; usage accumulation math; truncation on oversized blocks.
- **Degradation matrix**: each row of the 3.4 table.
- **Equivalence**: n=2 cascade produces the same upstream call shape as parallel with 2 members.
- **Budget**: mid-ladder `total_seconds` exhaustion jumps to final fuse.
- **Integration (TestClient)**: full SSE stream for `model: "OpenFusion Cascade"` — progress
  stages in order, final content streamed by the judge, usage event with rung entries; and
  non-streaming `buffer_synthesis` path.
- **Validation**: n=1 rejection, `aggregator: vote` rejection, mixed-tier rejection.

**Effort**: ~1.5–2 days including tests (post-groundwork).

---

## 4. Rollout order

| Step | Content | Depends on | Effort |
|------|---------|-----------|--------|
| 0a | FUSION-REVIEW F1/F2 shared prompt builder | — | 2–3 hr |
| 0b | F7 empty-content → failure; F13 body sanitizer | — | 1 hr |
| 0c | Tier field, `from_member`, `resolve_strategy_config`, name map | — | 2–3 hr |
| 1 | `Strategy.PARALLEL` + tests + example config | 0c (0a nice-to-have) | 0.5 day |
| 2 | `Strategy.CASCADE` (`cascade.py`) + tests + example config | 0a, 0c (0b recommended) | 1.5–2 day |
| 3 | Playground: strategy picker entries, rung visualization for `cascade_rung` events | 1, 2 | optional |

Steps 0a/0b/0c are independent of each other and parallelizable. Step 1 ships value on its own;
step 2 does not block on step 1 (only on the groundwork) but reviewing them in that order is
easier since cascade's final rung reuses everything parallel exercises.

---

## 5. Open decisions (defaults chosen; flag if wrong)

1. **Cascade rung semantics**: ~~open~~ **confirmed by user 2026-07-07** as *merge* — rung k
   aggregates {carried-forward aggregate A(k−1), tier-k's own independent proposal P_k}, with the
   first rung fusing the two lowest raw proposals (P₀, P₁) by tier 1. The *refine* variant stays
   deferred to a `cascade_mode` knob.
2. **Top-tier model proposes in parallel mode**: yes (it is in the list). If a deployment wants a
   judge-only top model, they set `judge:` explicitly and keep it out of `panel`.
3. **`layer` field**: removed in favor of `tier` (it was never read). If someone external is
   already setting it in YAML, pydantic ignores unknown fields only if configured to — add it to
   the release notes.
4. **Rung failure = skip, not abort**: chosen for symmetry with panel degradation. A
   `strict_cascade` flag (mirroring `strict_two_layer`) can be added if a deployment needs
   fail-fast.
