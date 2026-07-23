"""Configuration loading for openfusion."""

from __future__ import annotations

import os
import re
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

import yaml
from pydantic import BaseModel, Field, field_validator

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class Strategy(StrEnum):
    PANEL = "panel"
    SELF_FUSION = "self_fusion"
    DEBATE = "debate"
    TWO_LAYER = "two_layer"
    PARALLEL = "parallel"
    CASCADE = "cascade"


class RouterMode(StrEnum):
    """How the pre-panel router decides between fusing and a single model."""

    HEURISTIC = "heuristic"  # cheap prompt-shape signals decide
    MODEL = "model"  # a small classifier model decides (falls back to heuristic)
    ALWAYS = "always"  # always fuse
    NEVER = "never"  # always answer with a single pass-through call


class Preset(StrEnum):
    """One-word panel recipes, mirroring OpenRouter Fusion's Quality/Budget switch.

    A preset expands to a diverse OpenRouter panel + judge with web tools enabled
    (the regime where bench/FINDINGS.md shows synthesis actually beats the best
    single member). Anything the user sets explicitly in YAML wins over the preset.
    """

    QUALITY = "quality"
    BUDGET = "budget"


# Each preset is a diverse panel (different model families take different
# search/fetch trajectories → complementary evidence for the judge to fuse) plus
# a strong judge. Models match the repo's example configs and validated bench runs.
_PRESETS: dict[Preset, dict[str, Any]] = {
    Preset.QUALITY: {
        "panel_models": [
            "anthropic/claude-sonnet-4",
            "google/gemini-3-pro",
            "deepseek/deepseek-v4-pro",
        ],
        "judge_model": "anthropic/claude-sonnet-4",
        "pass_through_model": "anthropic/claude-sonnet-4",
    },
    Preset.BUDGET: {
        "panel_models": [
            "openai/gpt-4o-mini",
            "deepseek/deepseek-v4-pro",
            "moonshotai/kimi-k2.6",
        ],
        "judge_model": "deepseek/deepseek-v4-pro",
        "pass_through_model": "openai/gpt-4o-mini",
    },
}


class Aggregator(StrEnum):
    """How panel responses are combined into the final answer."""

    JUDGE = "judge"  # a judge model synthesizes one answer
    VOTE = "vote"  # majority vote over panel answers (self-consistency)
    RANKED = "ranked"  # the judge picks the single best answer (no synthesis)


class JudgeTransport(StrEnum):
    CHAT_COMPLETIONS = "chat_completions"
    ANTHROPIC = "anthropic"
    ANTIGRAVITY = "antigravity"
    OPENAI_CODEX_RESPONSES = "openai_codex_responses"
    COMMANDCODE = "commandcode"


class AuthType(StrEnum):
    API_KEY = "api_key"
    ANTHROPIC_OAUTH = "anthropic_oauth"
    ANTIGRAVITY_OAUTH = "antigravity_oauth"
    OPENAI_CODEX_OAUTH = "openai_codex_oauth"
    COMMAND_CODE = "command_code"
    COMMANDCODE_OAUTH = "commandcode_oauth"
    OPENAI_RESPONSES = "openai_responses"


class AnthropicAuthConfig(BaseModel):
    access_token: str | None = None
    refresh_token: str | None = None


class AntigravityAuthConfig(BaseModel):
    access_token: str | None = None
    refresh_token: str | None = None
    project_id: str | None = None


class PanelMember(BaseModel):
    base_url: str
    api_key: str
    model: str
    label: str | None = None
    extra_body: dict[str, Any] | None = None
    auth_type: AuthType = Field(default=AuthType.API_KEY)
    anthropic: AnthropicAuthConfig | None = None
    antigravity: AntigravityAuthConfig | None = None
    # TODO: retire `layer` in favor of `tier` (layer is never read; tier is the canonical field)
    layer: int = Field(default=1, ge=1, le=10)
    tier: int | None = Field(default=None, ge=1, le=10)
    # Per-member input context budget in tokens. Drives how the L2 packet
    # (user task + L1 expert answers) is compacted before being sent to this
    # model. When None, falls back to _DEFAULT_MODEL_CONTEXT_TOKENS based on
    # the model name. Set explicitly in openfusion.yaml to override the default
    # for small-context models (e.g. 8k legacy) or to declare the true limit
    # for models the lookup table doesn't know about.
    max_input_tokens: int | None = Field(default=None, ge=1)
    # Optional omp provider name (e.g. "kimi-code"). When set, the static
    # api_key is replaced at request time with a short-lived credential
    # fetched via ``omp token <omp_provider>``, cached in-process with
    # skew-aware JWT-expiry refresh. Falls back to api_key on any failure.
    omp_provider: str | None = None

    @field_validator("base_url")
    @classmethod
    def strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")


class JudgeConfig(BaseModel):
    base_url: str
    api_key: str
    model: str
    max_panel_tokens: int = Field(default=120_000, ge=1)
    transport: JudgeTransport = Field(default=JudgeTransport.CHAT_COMPLETIONS)
    # Optional omp provider name (e.g. "kimi-code"). When set, the static
    # api_key is replaced at request time with a short-lived credential
    # fetched via ``omp token <omp_provider>``, cached in-process with
    # skew-aware JWT-expiry refresh. Falls back to api_key on any failure.
    omp_provider: str | None = None

    @field_validator("transport", mode="before")
    @classmethod
    def normalize_transport(cls, value: Any) -> JudgeTransport:
        if isinstance(value, JudgeTransport):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower().replace("-", "_")
            try:
                return JudgeTransport(normalized)
            except ValueError as exc:
                raise ValueError(f"invalid judge transport: {value}") from exc
        raise ValueError("transport must be a string or JudgeTransport")

    @field_validator("base_url")
    @classmethod
    def strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")

    _JUDGE_AUTH_MAP: ClassVar[dict[str, str]] = {
        JudgeTransport.CHAT_COMPLETIONS: AuthType.API_KEY,
        JudgeTransport.ANTHROPIC: AuthType.ANTHROPIC_OAUTH,
        JudgeTransport.ANTIGRAVITY: AuthType.ANTIGRAVITY_OAUTH,
        JudgeTransport.OPENAI_CODEX_RESPONSES: AuthType.OPENAI_CODEX_OAUTH,
        JudgeTransport.COMMANDCODE: AuthType.COMMANDCODE_OAUTH,
    }

    _AUTH_TO_TRANSPORT: ClassVar[dict[str, str]] = {
        AuthType.API_KEY: JudgeTransport.CHAT_COMPLETIONS,
        AuthType.ANTHROPIC_OAUTH: JudgeTransport.ANTHROPIC,
        AuthType.ANTIGRAVITY_OAUTH: JudgeTransport.ANTIGRAVITY,
        AuthType.OPENAI_CODEX_OAUTH: JudgeTransport.OPENAI_CODEX_RESPONSES,
        AuthType.COMMANDCODE_OAUTH: JudgeTransport.COMMANDCODE,
    }

    @classmethod
    def from_member(cls, member: PanelMember, *, max_panel_tokens: int = 120_000) -> JudgeConfig:
        """Inverse of as_member(): promote a PanelMember to a JudgeConfig.

        Known limitation: JudgeConfig has no extra_body/max_input_tokens, so
        member-specific upstream quirks are lost. Acceptable for v1.
        """
        transport = cls._AUTH_TO_TRANSPORT.get(member.auth_type, JudgeTransport.CHAT_COMPLETIONS)
        return cls(
            base_url=member.base_url,
            api_key=member.api_key,
            model=member.model,
            transport=transport,
            max_panel_tokens=max_panel_tokens,
            omp_provider=member.omp_provider,
        )

    def as_member(self, label: str = "judge") -> PanelMember:
        """Create a PanelMember from this judge config with auth_type from transport."""
        return PanelMember(
            base_url=self.base_url,
            api_key=self.api_key,
            model=self.model,
            label=label,
            auth_type=self._JUDGE_AUTH_MAP.get(self.transport, AuthType.API_KEY),
            omp_provider=self.omp_provider,
        )


class CompressorConfig(BaseModel):
    """Optional LLM-based user-message compressor for the two-layer (1M MoA) flow.

    When configured and the user message overflows the smallest L2 budget, a
    single shared compressor call summarizes the user task to fit. Result is
    shared across all L2 members. When unset, openfusion falls back to
    mechanical head/tail character truncation (no model call).

    The compressor model should have a context window at least as large as
    the largest user message you want to handle (typically 1M-class).
    """

    base_url: str
    api_key: str
    model: str
    label: str | None = None
    extra_body: dict[str, Any] | None = None
    max_input_tokens: int | None = Field(default=None, ge=1)
    # Max output tokens for the compressed user message. Compression prompts
    # ask the model to target `target_chars` chars in the output, so this
    # should be sized to that target.
    max_output_tokens: int = Field(default=4096, ge=1)


class SelfFusionConfig(BaseModel):
    n: int = Field(default=3, ge=1, le=16)
    temperature_spread: list[float] = Field(default_factory=lambda: [0.3, 0.7, 1.0])
    seed_offset: bool = True


_DEFAULT_FUSE_KEYWORDS = [
    "compare",
    "trade-off",
    "tradeoff",
    "analyze",
    "analyse",
    "evaluate",
    "design",
    "research",
    "pros and cons",
    "why",
    "explain",
    "critique",
    "recommend",
]


class Tier(StrEnum):
    """Rough capability/cost band for model routing."""

    FAST = "fast"  # cheap, for simple prompts
    BALANCED = "balanced"
    STRONG = "strong"  # frontier, for hard prompts


class RouteModel(BaseModel):
    """A candidate the router can send a single prompt to (cost/quality band)."""

    model: str
    tier: Tier = Tier.BALANCED
    base_url: str | None = None  # falls back to the default upstream credentials
    api_key: str | None = None


class RouterConfig(BaseModel):
    """Per-prompt gate: send simple prompts to a single model, fuse hard ones.

    Disabled by default — when off, every `openfusion` request is fused. When on,
    short/simple prompts are answered by one pass-through call (cheaper, faster)
    and only prompts that look like they benefit from a panel are fused. When
    ``route_models`` is set, the single-model branch picks the best model for the
    prompt by difficulty (set ``mode: never`` for pure routing with no fusion).
    """

    enabled: bool = False
    mode: RouterMode = RouterMode.HEURISTIC
    min_chars: int = Field(default=280, ge=0)
    fuse_keywords: list[str] = Field(default_factory=lambda: list(_DEFAULT_FUSE_KEYWORDS))
    # For mode=model: a small/cheap model that answers FUSE or SOLO. Falls back
    # to the heuristic if unset or if the classification call fails.
    classifier: PanelMember | None = None
    classifier_max_tokens: int = Field(default=4, ge=1, le=64)
    # Candidates for the single-model (SOLO) branch; empty = use the default
    # pass-through model.
    route_models: list[RouteModel] = Field(default_factory=list)
    # Adaptive panel sizing (adopted from opensquilla's difficulty-scaled
    # router_dynamic ensemble): when a request is routed FUSE, prompts below
    # STRONG tier run a reduced panel of the first `balanced_panel_members`
    # configured members (config order = operator preference). STRONG-tier
    # prompts always get the full panel. Only applies to Strategy.PANEL.
    adaptive_panel: bool = False
    balanced_panel_members: int = Field(default=2, ge=1)


class DebateConfig(BaseModel):
    """Multi-round panel: members revise after seeing each other's answers."""

    rounds: int = Field(default=1, ge=1, le=3)


class LimitsConfig(BaseModel):
    """Concurrency and per-key rate limits for serving public traffic.

    Both default to 0 (unlimited), preserving the MVP behavior. ``max_in_flight``
    caps concurrent fusion requests; ``rate_limit_per_minute`` is a fixed-window
    cap per gateway key (or per client when no key is presented).
    """

    max_in_flight: int = Field(default=0, ge=0)
    rate_limit_per_minute: int = Field(default=0, ge=0)


class QuorumConfig(BaseModel):
    """Early-exit for the single-layer panel wave (adopted from opensquilla).

    When ``min_members`` > 0 and that many members have succeeded, the
    remaining members get ``grace_seconds`` to finish before being cancelled
    and recorded as failures. 0 disables quorum (wait for every member — the
    default, preserving existing behavior). Purely a latency optimization:
    the all-members-failed error path is unchanged. Ignored by the two-layer
    and cascade strategies, whose stage semantics need every member. With
    Strategy.DEBATE, quorum trims the panel before debate rounds begin, so
    debate proceeds among the quorum survivors.
    """

    min_members: int = Field(default=0, ge=0)
    grace_seconds: float = Field(default=0.0, ge=0.0)


class CacheConfig(BaseModel):
    """Prompt caching for the self-fusion shared prefix (provider-dependent).

    When enabled, panel calls mark the prompt with OpenRouter/Anthropic-style
    ``cache_control`` breakpoints so the N self-fusion samples reuse the cached
    prefix. A no-op on providers that ignore the marker.
    """

    enabled: bool = False


class ResponseCacheConfig(BaseModel):
    """In-process cache of fused answers, keyed by prompt + recipe.

    When enabled, an identical request (same messages, panel, judge, aggregator,
    tools, and token cap) is served from memory — instant and free — until it
    expires. Off by default.
    """

    enabled: bool = False
    ttl_seconds: int = Field(default=300, ge=1)
    max_entries: int = Field(default=512, ge=1)


class AnalysisConfig(BaseModel):
    """Expose the judge's structured analysis as a separate SSE ``analysis`` event."""

    emit: bool = False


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


class TimeoutsConfig(BaseModel):
    member_seconds: float = Field(default=1200.0, gt=0)
    judge_seconds: float = Field(default=1800.0, gt=0)
    total_seconds: float = Field(default=3000.0, gt=0)


class GatewayAuthConfig(BaseModel):
    api_keys: list[str] = Field(default_factory=list)


class CostControlsConfig(BaseModel):
    """Token ceilings used to keep live provider calls bounded."""

    pass_through_max_tokens: int | None = Field(default=None, ge=1)
    panel_max_tokens: int | None = Field(default=None, ge=1)
    judge_max_tokens: int | None = Field(default=None, ge=1)


class ToolsConfig(BaseModel):
    """Server-side tools made available to panel members (and optionally the judge).

    Uses OpenRouter's agentic server tools (`openrouter:web_search` /
    `openrouter:web_fetch`), which the model calls in a loop and OpenRouter
    executes upstream, returning a final content answer — so no client-side
    tool-call loop is needed. `excluded_domains` is forwarded to web_search
    (and as blocked_domains to web_fetch) to prevent benchmark contamination.
    """

    web_search: bool = False
    web_fetch: bool = True
    max_results: int = Field(default=5, ge=1, le=20)
    engine: str = "auto"  # auto | native | exa
    excluded_domains: list[str] = Field(default_factory=list)
    apply_to_judge: bool = False


class PassThroughConfig(BaseModel):
    """Single upstream used for non-fusion model pass-through and tool calls."""

    base_url: str
    api_key: str
    model: str
    auth_type: AuthType = Field(default=AuthType.API_KEY)
    extra_body: dict[str, Any] | None = None

    @field_validator("base_url")
    @classmethod
    def strip_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")


class OpenFusionConfig(BaseModel):
    preset: Preset | None = None
    strip_thinking: bool = True
    strategy: Strategy = Strategy.SELF_FUSION
    aggregator: Aggregator = Aggregator.JUDGE
    panel: list[PanelMember] = Field(default_factory=list)
    layer1_panel: list[PanelMember] = Field(default_factory=list)
    layer2_panel: list[PanelMember] = Field(default_factory=list)
    # Optional compressor for the 1M MoA two-layer flow. When set and the user
    # message overflows the smallest L2 budget, a single shared compressor call
    # summarizes the user task to fit. When unset, head/tail truncation is used.
    compressor: CompressorConfig | None = None
    judge: JudgeConfig | None = None
    self_fusion: SelfFusionConfig = Field(default_factory=SelfFusionConfig)
    debate: DebateConfig = Field(default_factory=DebateConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    quorum: QuorumConfig = Field(default_factory=QuorumConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    response_cache: ResponseCacheConfig = Field(default_factory=ResponseCacheConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    trace: TraceConfig = Field(default_factory=TraceConfig)
    timeouts: TimeoutsConfig = Field(default_factory=TimeoutsConfig)
    gateway: GatewayAuthConfig = Field(default_factory=GatewayAuthConfig)
    cost_controls: CostControlsConfig = Field(default_factory=CostControlsConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    pass_through: PassThroughConfig | None = None
    # Extra models reachable by direct model-id pass-through (e.g. Anthropic via
    # anthropic_oauth). These do NOT participate in fusion panel/layer/judge —
    # they are only indexed for direct addressing via `model: <id>`.
    extra_pass_through: list[PanelMember] = Field(default_factory=list)
    fusion_model_name: str = "openfusion"
    fusion_display_name: str = "OpenFusion SingleLayer MoA"
    # Allow clients to override panel/judge/preset/tools per request via the
    # `openfusion` request field (used by the playground). Off by default: when
    # on it's still bounded by gateway auth, cost ceilings, and rate limits.
    allow_request_overrides: bool = False
    # Allow the upstream API key to be set at runtime from the playground UI.
    # On for the zero-config quick start; keep off for shared/hosted servers.
    allow_ui_api_key: bool = False
    # Emit each panel member's answer as an SSE `panel_answer` event (the
    # side-by-side view). Per-request via the `openfusion` override; off for the
    # plain API so intermediate answers aren't exposed by default.
    expose_panel: bool = False
    # When true (legacy default), any Layer 1 or Layer 2 member failure hard-fails
    # the entire two-layer (1M MoA) request. When false (default), failed members
    # are dropped and the request continues with the surviving members — graceful
    # degradation, matching the single-layer panel's behavior. Independent of
    # `strategy` (only affects Strategy.TWO_LAYER). All-failed layers still hard-fail.
    strict_two_layer: bool = False

    def resolved_pass_through(self) -> PassThroughConfig:
        if self.pass_through is not None:
            return self.pass_through
        if not self.panel:
            raise ValueError("pass_through is required when panel is empty")
        member = self.panel[0]
        return PassThroughConfig(
            base_url=member.base_url,
            api_key=member.api_key,
            model=member.model,
        )

    def pass_through_members(self) -> dict[str, PanelMember]:
        """Index every configured upstream model by its ``model`` id.

        Lets clients hit the openfusion URL with ``model: <member_model>`` and
        get a direct pass-through to the real upstream — no need to know each
        provider's ``base_url``, ``api_key``, or ``auth_type``. Sources, in
        priority order (earlier entries win on duplicate model ids):

          1. ``panel`` (single-layer fan-out members)
          2. ``layer1_panel`` + ``layer2_panel`` (MoA two-layer members)
          3. ``judge`` + ``compressor``
          4. ``pass_through`` (single-model router / solo branch)

        This is what makes the openfusion endpoint a single URL through which
        every "model used in the panel" is reachable.
        """
        out: dict[str, PanelMember] = {}

        def add(member: PanelMember) -> None:
            if member.model not in out:
                out[member.model] = member

        for m in self.panel:
            add(m)
        for m in self.layer1_panel:
            add(m)
        for m in self.layer2_panel:
            add(m)
        if self.judge is not None:
            add(self.judge.as_member(label="judge"))
        if self.compressor is not None:
            add(
                PanelMember(
                    base_url=self.compressor.base_url,
                    api_key=self.compressor.api_key,
                    model=self.compressor.model,
                    label=self.compressor.label or "compressor",
                    extra_body=self.compressor.extra_body,
                    max_input_tokens=self.compressor.max_input_tokens,
                )
            )
        if self.pass_through is not None:
            add(
                PanelMember(
                    base_url=self.pass_through.base_url,
                    api_key=self.pass_through.api_key,
                    model=self.pass_through.model,
                    label="pass-through",
                    auth_type=self.pass_through.auth_type,
                    extra_body=self.pass_through.extra_body,
                )
            )
        for m in self.extra_pass_through:
            add(m)
        return out


def _apply_preset(raw: dict[str, Any]) -> dict[str, Any]:
    """Fill panel/judge/tools defaults from a named preset.

    Runs before env expansion so the injected ``${OPENROUTER_API_KEY}``
    placeholders go through the same fail-fast expansion as hand-written YAML.
    Every value the user set explicitly takes precedence over the preset.
    """
    preset_name = raw.get("preset")
    if not preset_name:
        return raw

    spec = _PRESETS[Preset(preset_name)]
    raw.setdefault("strategy", Strategy.PANEL.value)
    raw.setdefault("aggregator", Aggregator.JUDGE.value)
    # Tools on by default: FINDINGS.md shows fusion only beats the best single
    # member when panelists do real research, so a preset should land there.
    tools = dict(raw.get("tools") or {})
    tools.setdefault("web_search", True)
    tools.setdefault("web_fetch", True)
    raw["tools"] = tools

    api_key = "${OPENROUTER_API_KEY}"
    if not raw.get("panel"):
        raw["panel"] = [
            {
                "base_url": OPENROUTER_BASE_URL,
                "api_key": api_key,
                "model": model,
                "label": f"panel-{index}",
            }
            for index, model in enumerate(spec["panel_models"])
        ]
    if not raw.get("judge"):
        raw["judge"] = {
            "base_url": OPENROUTER_BASE_URL,
            "api_key": api_key,
            "model": spec["judge_model"],
        }
    if not raw.get("pass_through"):
        raw["pass_through"] = {
            "base_url": OPENROUTER_BASE_URL,
            "api_key": api_key,
            "model": spec["pass_through_model"],
        }
    return raw


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):

        def replacer(match: re.Match[str]) -> str:
            env_name = match.group(1)
            env_value = os.environ.get(env_name)
            if env_value is None:
                raise ValueError(
                    f"Environment variable {env_name} is not set. "
                    f"Export it before starting, e.g. `export {env_name}=...`, "
                    f"or replace the ${{{env_name}}} placeholder in your config."
                )
            return env_value.replace("\r", "").strip()

        return _ENV_PATTERN.sub(replacer, value)
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    return value


def _load_gateway_keys(raw: dict[str, Any]) -> list[str]:
    gateway = raw.get("gateway", {})
    keys = list(gateway.get("api_keys", []))
    env_keys = os.environ.get("OPENFUSION_API_KEYS", "").strip()
    if env_keys:
        keys.extend(key.strip() for key in env_keys.split(",") if key.strip())
    return keys


def quickstart_config() -> OpenFusionConfig:
    """Zero-config default so `openfusion` boots with no YAML and no env key.

    Uses the Budget preset with web tools on. The OpenRouter key is read from
    OPENROUTER_API_KEY if present, otherwise left empty so the user can paste it
    into the playground. UI key entry and per-request overrides are enabled so
    the quick start "just works"; a hosted server should ship a real config.
    """
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        from openfusion.credentials import load_saved_key

        key = load_saved_key() or ""
    spec = _PRESETS[Preset.BUDGET]
    return OpenFusionConfig(
        preset=Preset.BUDGET,
        strategy=Strategy.PANEL,
        panel=[
            PanelMember(base_url=OPENROUTER_BASE_URL, api_key=key, model=model, label=f"panel-{i}")
            for i, model in enumerate(spec["panel_models"])
        ],
        judge=JudgeConfig(base_url=OPENROUTER_BASE_URL, api_key=key, model=spec["judge_model"]),
        pass_through=PassThroughConfig(
            base_url=OPENROUTER_BASE_URL, api_key=key, model=spec["pass_through_model"]
        ),
        tools=ToolsConfig(web_search=True, web_fetch=True),
        cost_controls=CostControlsConfig(
            pass_through_max_tokens=1024, panel_max_tokens=1024, judge_max_tokens=1024
        ),
        allow_ui_api_key=True,
        allow_request_overrides=True,
    )


def load_config(path: str | Path | None = None) -> OpenFusionConfig:
    """Load configuration from YAML and environment variables.

    With no config file and no explicit path, returns the zero-config quick-start
    default (Budget preset) so the server boots and the key can be added in the UI.
    """
    config_path = Path(path or os.environ.get("OPENFUSION_CONFIG", "openfusion.yaml"))
    if not config_path.exists():
        if path is None:
            return quickstart_config()
        raise FileNotFoundError(
            f"Config file not found: {config_path}. "
            "Copy an example to get started, e.g. "
            "`cp examples/preset.yaml.example openfusion.yaml`, "
            "then set OPENROUTER_API_KEY."
        )

    with config_path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    raw = _apply_preset(raw)
    raw["gateway"] = {"api_keys": _load_gateway_keys(raw)}
    expanded = _expand_env(raw)
    return OpenFusionConfig.model_validate(expanded)


# Map of well-known fusion model names to their Strategy.  Used by server.py
# for both `wants_fusion` detection and model-name → strategy override, and by
# /v1/models to surface them all without scattered string literals.
FUSION_MODEL_STRATEGIES: dict[str, Strategy] = {
    "OpenFusion 1M MoA": Strategy.TWO_LAYER,
    "OpenFusion Parallel": Strategy.PARALLEL,
    "OpenFusion Cascade": Strategy.CASCADE,
}


# Tiered fusion names: parallelN / cascadeN run the strategy over panel tiers
# 0..N (0-indexed; config order unless explicit `tier` fields) with the tier-N
# member as judge / final rung. Recognized case-insensitively.
_TIERED_FUSION_RE = re.compile(r"^(parallel|cascade)(\d+)$", re.IGNORECASE)


def parse_tiered_fusion_model(name: Any) -> tuple[Strategy, int] | None:
    """Return (strategy, top_tier) for 'parallelN'/'cascadeN', else None.

    top_tier is the 0-indexed top of the ladder; range validation against the
    configured panel happens in apply_tiered_fusion, not here.
    """
    match = _TIERED_FUSION_RE.match(str(name or "").strip())
    if not match:
        return None
    strategy = Strategy.PARALLEL if match.group(1).lower() == "parallel" else Strategy.CASCADE
    return strategy, int(match.group(2))


def apply_tiered_fusion(
    cfg: OpenFusionConfig,
    strategy: Strategy,
    top_tier: int,
    model_name: str,
) -> OpenFusionConfig:
    """Trim the panel to tiers 0..top_tier and force the tier-N member as judge.

    The suffix defines where the ladder ends, so any config-level ``judge`` is
    deliberately replaced by the top member (default max_panel_tokens). Tier
    order follows the same rule as resolve_strategy_config: explicit ``tier``
    fields (all-or-none) sorted ascending with stable index tie-break,
    otherwise list position. Raises ValueError (caller maps to HTTP 400) for
    an empty panel, mixed tier config, or out-of-range top_tier.
    """
    members = cfg.panel
    if not members:
        raise ValueError(f"{model_name!r} requires a configured panel")
    max_tier = len(members) - 1
    if not 1 <= top_tier <= max_tier:
        raise ValueError(
            f"{model_name!r} is out of range for this server's {len(members)}-member "
            f"panel: valid names are parallel1..parallel{max_tier} and "
            f"cascade1..cascade{max_tier}"
        )
    has_explicit = [m.tier is not None for m in members]
    if any(has_explicit) and not all(has_explicit):
        raise ValueError(
            "Mixed tier configuration: either all panel members must set 'tier' "
            "explicitly or none may. Remove 'tier' from all members or set it on all."
        )
    if all(has_explicit):
        order = sorted(range(len(members)), key=lambda i: (members[i].tier, i))
    else:
        order = list(range(len(members)))
    chosen = [members[i] for i in order[: top_tier + 1]]
    return cfg.model_copy(
        update={
            "strategy": strategy,
            "panel": chosen,
            "judge": JudgeConfig.from_member(chosen[-1]),
            "fusion_model_name": model_name,
            "fusion_display_name": model_name,
        }
    )


def resolve_strategy_config(cfg: OpenFusionConfig) -> OpenFusionConfig:
    """Auto-derive judge from the highest-tier panel member for PARALLEL/CASCADE.

    Rules:
    - Only acts when strategy is PARALLEL or CASCADE and cfg.judge is None.
    - An explicit cfg.judge always wins (allows aggregating with an out-of-panel model).
    - Tier resolution: if any member sets `tier`, all must (mixed = ValueError).
      If none set it, positional index+1 is used.
    - Ties on the top tier: first-listed member wins (deterministic).
    - Returns cfg unchanged for all other strategies.
    """
    if cfg.strategy not in (Strategy.PARALLEL, Strategy.CASCADE):
        return cfg

    if cfg.strategy == Strategy.CASCADE:
        if len(cfg.panel) < 2:
            raise ValueError(
                "Cascade strategy requires at least 2 panel members "
                "(need a ladder), but only "
                f"{len(cfg.panel)} configured."
            )
        if cfg.aggregator != Aggregator.JUDGE:
            raise ValueError(
                "Cascade strategy requires aggregator: judge "
                "(vote/ranked have no meaning for the final rung)."
            )

    members = cfg.panel
    if not members:
        return cfg

    # Validate tiers BEFORE the explicit-judge early return so a mixed-tier
    # misconfig surfaces the same ValueError whether or not a judge is set
    # (otherwise it would slip through to run_cascade as a 502 instead of 400).
    has_explicit = [m.tier is not None for m in members]
    if any(has_explicit) and not all(has_explicit):
        raise ValueError(
            "Mixed tier configuration: either all panel members must set 'tier' "
            "explicitly or none may. Remove 'tier' from all members or set it on all."
        )

    # An explicit judge wins (allows aggregating with an out-of-panel model).
    if cfg.judge is not None:
        return cfg

    tiers = [m.tier for m in members] if all(has_explicit) else list(range(1, len(members) + 1))

    max_tier = max(tiers)
    top_index = next(i for i, t in enumerate(tiers) if t == max_tier)
    derived_judge = JudgeConfig.from_member(members[top_index])
    return cfg.model_copy(update={"judge": derived_judge})
