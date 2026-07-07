# openfusion Model Fusion Framework — Code Review

**Date**: 2026-07-07 (supersedes the 2026-06-24 review below the fold)
**Scope**: `openfusion/` package, `tests/`, `docs/`, `examples/`
**Status**: Findings only — no code changes applied
**Baseline**: `python -m pytest -q` → 218 passed, 1 skipped

---

## 1. Executive Summary

openfusion is a thin, stateless FastAPI proxy that implements mixture-of-agents fusion as an
OpenAI-compatible drop-in. A request to `model: "openfusion"` fans out to a configured panel of
upstream LLMs, then aggregates their responses via one of three strategies: **judge synthesis**,
**majority vote**, or **ranked choice**. A fourth panel strategy, **two-layer MoA** ("OpenFusion 1M
MoA"), runs a wave of long-context models first and synthesizes their output through a second wave.

The architecture remains clean and the module boundaries well-documented. Since the 2026-06-24
review, the two P0s there (`panel.py:190` bare `raise`, missing 429 retry in `_call_member`) are
fixed, and a `LimitsConfig.max_in_flight` concurrency cap now exists. This pass focuses on the
fusion mechanism itself — prompt construction, streaming, and cross-aggregator consistency — and
surfaces five new P0s, the most consequential being that **the judge never sees the client's
system prompt** and **streaming is fully buffered for every fused request, not just tool-call
ones**.

---

## 2. Architecture & Data Flow

```
Client POST /v1/chat/completions { model: "openfusion", stream: true }
  │
  ▼
server.py:chat_completions
  │  ├─ Gateway auth (OPENFUSION_API_KEYS)
  │  ├─ Rate limit + concurrency cap (limits.py: RequestLimiter)
  │  ├─ Cost ceiling validation (max_tokens)
  │  ├─ Router gate (optional: fuse → solo)
  │  ├─ Tool gate (client-side tools → pass-through)
  │  └─ Response cache check
  │
  ▼ (if fusion requested)
panel.py:gather_panel
  │  ├─ expand_panel_members (self_fusion → N copies with temp/seed variants)
  │  ├─ Single-layer: asyncio.gather over all members (concurrent, panel-wide deadline)
  │  ├─ Two-layer (1M MoA): L1 wave → optional compressor → L2 wave over L1 answers
  │  ├─ Per-member timeout (timeouts.member_seconds) + panel-wide timeout (timeouts.total_seconds)
  │  ├─ Graceful degrade: MemberFailure → proceed if ≥1 survived
  │  └─ Debate rounds (optional: members revise after seeing peers)
  │
  ▼
Aggregator (one of):
  ├─ synthesize.py:synthesize   → judge streams text deltas
  ├─ vote.py:majority_vote      → pick winner by extracted answer key
  └─ ranked.py:ranked_and_stream → judge picks best panel response
  │
  ▼
stream.py
  │  ├─ Wrap deltas into OpenAI SSE chunks (id, created, model)
  │  ├─ Emit event: progress while panel runs
  │  ├─ Emit event: usage with per-member breakdown
  │  └─ [DONE]
  │
  ▼
Client receives streamed (or buffered, see 4.1) synthesized answer
```

**Key modules** (from `docs/ARCHITECTURE.md`):

| Module | Responsibility | Must NOT do |
|--------|----------------|-------------|
| `server.py` | HTTP routes, auth, routing, cancellation | SSE framing, judge prompt logic |
| `config.py` | Typed config from YAML + env | HTTP or upstream calls |
| `cost.py` | Token ceilings and request cost policy | Provider-specific pricing math |
| `router.py` | Per-prompt fuse-vs-solo decision | SSE framing |
| `limits.py` | Concurrency cap + per-key rate limiting | HTTP, prompt/secret handling |
| `cache.py` | Prompt-cache breakpoint marking | HTTP or upstream calls |
| `upstream.py` | Shared httpx client for OpenAI-compatible APIs | Business logic about panels or judges |
| `panel.py` | Parallel fan-out, timeouts, degrade, debate rounds, two-layer MoA | SSE framing |
| `synthesize.py` / `vote.py` / `ranked.py` | Aggregators | SSE framing |
| `stream.py` | All OpenAI chunk/SSE framing, progress events | Judge prompt content decisions |
| `metrics.py` | In-process counters/latency/token+cost registry | HTTP, upstream calls, prompt/secret handling |

---

## 3. Strengths

- **Clean module boundaries.** Each file owns one concern; `ARCHITECTURE.md` explicitly lists what
  each module must NOT do. Easy to extend.
- **Graceful degradation.** Panel member failures are caught per-task; the request proceeds if ≥1
  member survives, at both the single-layer and two-layer (L1/L2) levels.
- **Config-driven recipes.** `Strategy`, `Aggregator`, `RouterMode`, `Preset`, `SelfFusionConfig`,
  `DebateConfig` are typed enums/models. Nine YAML templates in `examples/`.
- **Honest error envelope.** All failures return OpenAI-shaped
  `{"error": {"message", "type", "code"}}` with correct HTTP status (400 / 502).
- **Cost controls.** `CostPolicy` injects `max_tokens` ceilings and rejects over-limit client
  values per phase; panel calls clamp internally so one large `max_tokens` doesn't multiply across
  N calls.
- **Resilience since last review.** Panel members now retry on 429 with capped backoff
  (`_call_member`, panel.py); a global `max_in_flight` concurrency cap exists (`limits.py`).
- **Observability.** Structured upstream logs (phase, label, model, status, latency, usage/cost);
  Prometheus `/metrics`; no prompt/secret leakage.
- **Testability.** 30+ test files using `respx` for mocked upstream; integration tests with FastAPI
  `TestClient`.
- **Web UI.** React SPA in `web/` built into `openfusion/static/playground/` and shipped in the
  wheel — `pip`/`uvx` users get the UI with no Node toolchain.

---

## 4. Issues & Risks

### P0 — correctness / product-breaking

#### 4.1 The judge never sees the client's system prompt

**Files**: `synthesize.py:125-152` (`build_judge_messages`), `ranked.py:28-30`
(`_original_user_text`), `panel.py:726-742` (two-layer L2 packet), `panel.py:349-365`
(`_build_revision_messages`)

`build_judge_messages` filters out `role == "system"` and replaces it wholesale with
`JUDGE_SYSTEM_PROMPT`. The judge is instructed to "honor the original user's output format and
constraints exactly," but personas, output-format contracts, language requirements, and safety
constraints normally live in the client's system message — which only panel members ever see. The
judge can (and will) violate them whenever panel answers don't fully re-embody them in their own
text. The same blind spot exists in ranked selection, the two-layer L2 synthesis packet, and debate
revision prompts — four independent prompt builders, one shared bug.

**Recommendation**: Append the client system prompt to every judge/ranking/L2/debate prompt as a
clearly delimited "Original system instructions (must be honored)" block. Extract one shared
helper so the fix lands once.

#### 4.2 Multi-turn and multimodal conversations are corrupted before fusion prompts

**Files**: `synthesize.py:135-138`, `ranked.py:28-30`, `panel.py:355-358`, `panel.py:727-731`

`original_user_text` joins **all** non-system messages — user *and assistant* — with no role
labels, so the judge sees an unlabeled mix of both sides of the conversation. Worse,
`str(message.get("content"))` on OpenAI content-array messages (multimodal / tool-annotated
content) serializes to Python repr text (e.g. `[{'type': 'text', 'text': '...'}]`) instead of the
actual text. The two-layer L2 packet is harsher: it keeps only the **last** user message
(`panel.py:727-731`), silently dropping every prior turn.

**Recommendation**: One shared `render_transcript(messages)` that labels roles and extracts text
parts from content arrays; use it in all four prompt builders (synthesize, ranked, two-layer L2,
debate).

#### 4.3 Streaming is fully buffered even when no tools are involved

**File**: `stream.py:349-401` (`synthesize_and_stream`)

To safely extract `<tool_call>` blocks from judge output, the entire judge stream is buffered
before a single content chunk is emitted — unconditionally, regardless of whether the request
carries any client tools. Every fused streaming request gets progress events, then one giant final
chunk. This erases the primary UX benefit of `stream: true`.

**Recommendation**: Only buffer when `request_body.get("tools")` (or `functions`) is present;
otherwise stream deltas through directly, using the same chunk-boundary holdback trick
`_AnalysisSplitter` already applies for the analysis sentinel.

#### 4.4 Response cache poisoning on tool-call turns

**Files**: `stream.py:30-67` (`capture_stream`), `responsecache.py:14-34` (`cache_key`)

`capture_stream` accumulates only `delta.content`. A fused response that ends in `tool_calls`
yields no content deltas, so `on_complete("", usage)` caches an **empty answer**. With
`response_cache.enabled`, the next identical request replays empty content with
`finish_reason: "stop"`, silently breaking the client's tool loop. Compounding it, `cache_key`
never hashes `body.get("tools")`, so the same messages with and without tools collide on one
cache entry.

**Recommendation**: Skip `on_complete` caching when a `tool_calls` delta was observed; add a hash
of the request's `tools` to `cache_key`.

#### 4.5 Client disconnect does not cancel in-flight panel work

**Files**: `stream.py:156-182` (`gather_with_progress`), `panel.py:529-538` (`_await_wave`)

`gather_with_progress` spawns `gather_panel` as a bare `asyncio.create_task` with no
`try/finally` to cancel it when the generator is closed — which is exactly what happens on client
disconnect (Starlette closes the SSE generator chain). The careful cancellation logic in
`_await_wave` only triggers if the `gather_panel` task itself is cancelled, and nothing currently
does that. `cancel_event` is only checked between retry iterations in `_call_member`, so an
in-flight HTTP call runs to completion — up to the default `member_seconds` of **1200s** — burning
provider tokens on a request nobody is waiting on, with the orphaned task risking an "exception was
never retrieved" warning.

**Recommendation**: Wrap the consumer loop in `gather_with_progress` in `try/finally: task.cancel();
await task` (suppressing `CancelledError`). Consider also racing member awaits against
`cancel_event.wait()` for faster in-flight abort.

### P1 — aggregator robustness

#### 4.6 `ranked.py` missed the hardening the other aggregators got

**File**: `openfusion/ranked.py`

- Sets `body["max_tokens"] = 8` without stripping a client-supplied `max_completion_tokens` — the
  exact both-fields-present rejection (e.g. deepseek-v4) that `panel.py:290-291` and
  `synthesize.py:257-258` defensively handle elsewhere. Never strips `stream_options` / `store`
  either (nemotron / Mistral rejections handled in the other two paths).
- `max_tokens = 8` starves reasoning models: they spend the whole budget on reasoning, return empty
  content, and `_parse_choice` silently defaults to index 0 — a hidden first-member bias with no
  log line.
- No 429 retry (the synthesis judge retries 4×; the ranking judge can share the same
  rate-limited endpoint).
- No equivalent of `_truncate_panel_responses` — N long panel answers can overflow the judge's
  context with no truncation safety net.

**Recommendation**: Reuse the shared body-cleanup helper (see 4.13), raise the token cap (or
prefer `max_completion_tokens`), log (and optionally retry) on an unparseable rank, add the 429
retry, and cap injected panel text.

#### 4.7 Empty panel answers count as successes

**File**: `panel.py:193-210` (`_strip_think`), `upstream.py:232-235` (antigravity-only guard)

`_strip_think` returns `""` for an unterminated `<think>` block, and the OpenAI chat-completions
transport has no empty-content guard (only the antigravity transport does). An empty
`MemberResponse` is injected into the judge prompt as a blank expert block and counted as
"succeeded" in metrics and progress events.

**Recommendation**: In `_call_member`, treat empty extracted content as
`MemberFailure("empty response")` uniformly, independent of transport.

#### 4.8 Judge failure fails the whole request despite N good panel answers

**Files**: `synthesize.py`, `stream.py:379-389`

If the synthesis judge exhausts its 429 retries or otherwise errors, the client receives a hard
error even though the panel produced N usable answers sitting in memory.

**Recommendation**: Add a fallback chain on judge failure — try ranked selection, then fall back to
the first/most-agreeing panel answer with a `progress`/`analysis` note flagging the degraded path
(behind a config flag for deployments that prefer to fail strict).

#### 4.9 Judge mid-stream 429 retry can duplicate output

**File**: `synthesize.py:271-295`

The retry loop re-runs the *entire* judge stream on a 429. If any deltas were already yielded
before the failure, the client receives the answer prefix twice.

**Recommendation**: Track whether any delta has been yielded; only retry the request when nothing
has been emitted yet, otherwise surface the error.

### P2 — two-layer (1M MoA) design debt

#### 4.10 Hardcoding and drift in layer classification

**File**: `panel.py:620-651`

- L1 membership is decided by a hardcoded model-name substring set
  (`{"deepseek-v4-pro", "minimax-m3", "nemotron-3-super", "gemini-3.1-pro-preview"}`) — silently
  wrong the moment a model is renamed or a new 1M-context model is added.
- `PanelMember.layer` (`config.py:113`) exists as a field but is **never read** anywhere — the
  mechanism instead uses separate `layer1_panel` / `layer2_panel` lists. Either wire up `layer` or
  remove the dead field.
- The literal `"OpenFusion 1M MoA"` is duplicated across ≥4 call sites in `server.py` (models
  list, fusion detection, strategy override, pass-through exclusion).
- `expand_layer1_members` / `expand_layer2_members` are copy-paste duplicates, including a
  duplicated comment block (`panel.py:622-625`).

**Recommendation**: Classify L1 by `max_input_tokens >= threshold` (or actually use the `layer`
field), extract one `expand_layer_members(members, layer_name)`, and centralize the model-name
constant in `config.py`.

#### 4.11 Progress events are wrong for two-layer

**File**: `stream.py:138-140` vs. `panel.py:629-651`

`gather_with_progress` computes `total` from `expand_panel_members(config)`. When the layers are
derived from `config.panel` inside `gather_panel`'s fallback path, the original config's
`layer1_panel`/`layer2_panel` are still empty at the point `total` is computed — so the client sees
"Querying 0 models," and `completed` later exceeds `total` as `on_member` fires across both waves.

#### 4.12 Raw chain-of-thought flows into the L2 packet

**File**: `panel.py:657, 951`

Both L1 and L2 waves run with `strip_thinking=False`, so any `<think>` blocks a panel model emits
are embedded verbatim into `l1_text` — exactly the block the L2 budget math treats as "never
truncated." This directly contradicts the single-layer rationale for stripping thinking ("the
judge would wade through a member's raw reasoning as if it were the answer") and squeezes the
user-task budget on small-context L2 members.

**Recommendation**: If preserving L1 reasoning for L2 is intentional, make it an explicit config
knob and budget it separately rather than folding it into the "never truncated" expert-answer
block.

### P2 — cross-cutting

#### 4.13 Provider-quirk body cleanup is scattered and inconsistent

**Files**: `panel.py:288-291`, `panel.py:942-945`, `synthesize.py:257-259`, absent from `ranked.py`

The `stream_options` / `store` / `max_tokens`-vs-`max_completion_tokens` stripping needed for
strict upstream validators (nemotron, deepseek-v4, Mistral) is duplicated in three call sites and
missing from a fourth (`ranked.py`, see 4.6).

**Recommendation**: Extract one `sanitize_upstream_body(body, *, streaming: bool)` in
`upstream.py` so the next provider quirk is fixed in one place.

#### 4.14 `mark_cache_breakpoint` is not the "safe no-op" the docstring claims

**File**: `cache.py:40-43`

When `cache.enabled`, this rewrites a string system message into a content-block array for
*every* panel call. Strict OpenAI-compatible validators that require string-only system content
will reject the request outright — this is not a silent no-op for those providers.

**Recommendation**: Gate the rewrite per member (e.g. only for OpenRouter/Anthropic-style base
URLs), or make it opt-in per `PanelMember`.

#### 4.15 `vote.py` answer_key remains unfit for non-numeric tasks

**File**: `vote.py:20-30`

Unchanged from the prior review: reducing responses to their last number or last non-empty line
produces meaningless majorities for prose, code, or multi-part answers.

**Recommendation**: Document the limitation prominently, gate `VOTE` to numeric/math tasks, or
require panel members to emit a structured final-answer marker instead of heuristic extraction.

### P3 — polish

- `synthesize.py:179` annotates the return type with `AsyncIterator` but never imports it —
  harmless under `from __future__ import annotations`, but breaks `get_type_hints`/strict type
  checking.
- The Codex judge path builds judge messages twice (`synthesize.py:191` and `:205`); the first
  build (with the analysis instruction already appended) is discarded. The Codex path also
  bypasses `CostPolicy` and `tools.apply_to_judge` entirely — likely deliberate given Codex's own
  output caps, but undocumented as such.
- `_RANK_PROMPT` is included in both the system message and the user prompt (`ranked.py:40-45`).
- Router decisions remain unlogged (unchanged from prior review 4.10 below).
- `OPENFUSION_EXTRA_BODY` JSON parse errors are silently swallowed (`server.py:408`).
- Non-streaming paths (`buffer_vote`, `buffer_synthesis`, `buffer_ranked`) accept no
  `cancel_event` — no disconnect handling at all (a non-streaming variant of 4.5).
- Debate usage accounting drops first-round usage when a revision response carries none
  (`panel.py:407-410`).

---

## 5. Recommendations (Priority Order)

| Priority | Recommendation | Effort |
|----------|---------------|--------|
| P0 | Stream judge deltas when no client tools are present (4.3) | 1–2 hr |
| P0 | Shared prompt-builder: system prompt + role-labeled transcript, adopted in synthesize/ranked/L2/debate (4.1, 4.2) | 2–3 hr |
| P0 | Don't cache tool-call turns; hash `tools` into `cache_key` (4.4) | 30 min |
| P0 | Cancel the panel task on stream close in `gather_with_progress` (4.5) | 30 min |
| P1 | `ranked.py` body hygiene, retry, truncation, saner token cap (4.6) | 1 hr |
| P1 | Treat empty panel content as `MemberFailure` uniformly (4.7) | 15 min |
| P1 | Judge-failure fallback chain: judge → ranked → best panel answer (4.8) | 1–2 hr |
| P1 | No judge retry once a delta has been yielded (4.9) | 15 min |
| P2 | Config-driven L1 classification; dedupe layer expanders; fix progress totals (4.10, 4.11) | 2–3 hr |
| P2 | Make L1 reasoning pass-through to L2 an explicit, separately-budgeted knob (4.12) | 1 hr |
| P2 | Centralize upstream body sanitization (4.13) | 1 hr |
| P2 | Gate `mark_cache_breakpoint` per member (4.14) | 30 min |
| P2 | Gate `VOTE` aggregator to numeric/math tasks or improve key extraction (4.15) | 1 hr |
| P3 | Router decision logging, Codex double-build cleanup, misc polish | 1–2 hr |

---

## 6. Appendix — Key Code Locations

| Concern | File | Lines |
|---------|------|-------|
| Fusion request handler | `openfusion/server.py` | 389–545 |
| Panel fan-out (single-layer) | `openfusion/panel.py` | 1004–1064 |
| Panel fan-out (two-layer / 1M MoA) | `openfusion/panel.py` | 620–1002 |
| Panel member call | `openfusion/panel.py` | 238–338 |
| Self-fusion member expansion | `openfusion/panel.py` | 155–190 |
| Debate rounds | `openfusion/panel.py` | 341–414 |
| Judge synthesis | `openfusion/synthesize.py` | 172–295 |
| Judge prompt construction | `openfusion/synthesize.py` | 125–152 |
| Judge 429 retry | `openfusion/synthesize.py` | 268–295 |
| Majority vote | `openfusion/vote.py` | 20–61 |
| Ranked choice | `openfusion/ranked.py` | 59–98 |
| SSE framing / streaming synthesis | `openfusion/stream.py` | 257–453 |
| Streaming judge buffering (tool-call extraction) | `openfusion/stream.py` | 349–401 |
| Response cache key + capture | `openfusion/responsecache.py`, `openfusion/stream.py` | 14–34, 30–67 |
| Panel progress plumbing | `openfusion/stream.py` | 126–182 |
| Non-streaming buffer | `openfusion/stream.py` | 559–751 |
| Config loading | `openfusion/config.py` | 585–608 |
| Zero-config fallback | `openfusion/config.py` | 551–582 |
| Cost policy | `openfusion/cost.py` | — |
| Router heuristic | `openfusion/router.py` | — |
| Upstream client | `openfusion/upstream.py` | 44–452 |
| Response parsing | `openfusion/panel.py`, `openfusion/synthesize.py`, `openfusion/upstream.py` | — |
| Panel tests | `tests/test_panel.py` | — |
| Stream tests | `tests/test_stream.py` | — |
| Router tests | `tests/test_router.py` | — |
| Design doc | `DESIGN.md` | — |
| Architecture doc | `docs/ARCHITECTURE.md` | — |

---

## Appendix: 2026-06-24 review (superseded)

The original review below is retained for history. Items 4.1 and 4.2 from that pass (bare
`raise` at `panel.py:190`, missing 429 retry in `_call_member`) are **fixed** as of this pass.
Items 4.5 (response parsing), 4.6 (vote answer_key), 4.7 (response-builder duplication), and 4.10
(router decision logging) remain open and are re-numbered above as 4.15, 4.13/4.7-analog, and the
P3 polish list respectively.

> See git history for the full original review text (`docs/FUSION-REVIEW.md` prior to
> 2026-07-07), or the executive summary: openfusion's architecture was assessed as clean with
> well-documented module boundaries; the main gaps identified were operational resilience
> (429 retry policy mismatch, concurrency caps, logging) and edge-case robustness (response
> parsing, vote key extraction), plus one latent bug at `panel.py:190`.
