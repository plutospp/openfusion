"""Tests for configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from openfusion.config import (
    FUSION_MODEL_STRATEGIES,
    Aggregator,
    AuthType,
    JudgeConfig,
    JudgeTransport,
    OpenFusionConfig,
    PanelMember,
    Strategy,
    apply_tiered_fusion,
    load_config,
    parse_tiered_fusion_model,
    resolve_strategy_config,
)


def test_load_example_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key")
    config_path = tmp_path / "openfusion.yaml"
    example = Path("examples/default.yaml.example").read_text(encoding="utf-8")
    config_path.write_text(example, encoding="utf-8")

    config = load_config(config_path)

    assert config.strategy == Strategy.SELF_FUSION
    assert config.self_fusion.n == 3
    assert config.panel[0].api_key == "secret-key"
    assert config.judge is not None
    assert config.judge.api_key == "secret-key"
    assert config.cost_controls.pass_through_max_tokens == 1024
    assert config.cost_controls.panel_max_tokens == 512
    assert config.cost_controls.judge_max_tokens == 1024


def test_load_dev_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key")
    config_path = tmp_path / "openfusion.dev.yaml"
    example = Path("examples/dev.yaml.example").read_text(encoding="utf-8")
    config_path.write_text(example, encoding="utf-8")

    config = load_config(config_path)

    assert config.self_fusion.n == 2
    assert config.panel[0].model == "openai/gpt-4o-mini"
    assert config.cost_controls.pass_through_max_tokens == 80


def test_gateway_keys_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key")
    monkeypatch.setenv("OPENFUSION_API_KEYS", "alpha,beta")
    config_path = tmp_path / "openfusion.yaml"
    config_path.write_text(
        """
strategy: panel
panel:
  - base_url: https://example.com/v1
    api_key: ${OPENROUTER_API_KEY}
    model: test
judge:
  base_url: https://example.com/v1
  api_key: ${OPENROUTER_API_KEY}
  model: judge
""",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert "alpha" in config.gateway.api_keys
    assert "beta" in config.gateway.api_keys


def test_missing_env_var_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    config_path = tmp_path / "openfusion.yaml"
    config_path.write_text(
        """
panel:
  - base_url: https://example.com/v1
    api_key: ${OPENROUTER_API_KEY}
    model: test
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        load_config(config_path)


def test_budget_preset_expands_panel_judge_and_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key")
    config_path = tmp_path / "openfusion.yaml"
    config_path.write_text("preset: budget\n", encoding="utf-8")

    config = load_config(config_path)

    assert config.strategy == Strategy.PANEL
    assert config.aggregator == Aggregator.JUDGE
    assert len(config.panel) == 3
    assert all(member.api_key == "secret-key" for member in config.panel)
    assert config.judge is not None
    assert config.tools.web_search is True
    assert config.tools.web_fetch is True
    assert config.resolved_pass_through().model == "openai/gpt-4o-mini"


def test_explicit_config_overrides_preset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key")
    config_path = tmp_path / "openfusion.yaml"
    config_path.write_text(
        """
preset: quality
tools:
  web_search: false
panel:
  - base_url: https://example.com/v1
    api_key: ${OPENROUTER_API_KEY}
    model: my-own-model
""",
        encoding="utf-8",
    )

    config = load_config(config_path)

    # User-set values win; preset only fills the gaps (judge here).
    assert len(config.panel) == 1
    assert config.panel[0].model == "my-own-model"
    assert config.tools.web_search is False
    assert config.judge is not None
    assert config.judge.model == "anthropic/claude-sonnet-4"


def test_resolved_pass_through_from_panel() -> None:
    config = OpenFusionConfig.model_validate(
        {
            "panel": [
                {
                    "base_url": "https://example.com/v1",
                    "api_key": "key",
                    "model": "solo",
                }
            ]
        }
    )
    resolved = config.resolved_pass_through()
    assert resolved.model == "solo"


def test_actual_openfusion_config(monkeypatch: pytest.MonkeyPatch) -> None:
    required_vars = [
        "BYTEPLUS_API_KEY",
        "MINIMAX_API_KEY",
        "GEMINI_API_KEY",
        "ZAI_API_KEY",
        "NVIDIA_API_KEY",
        "AGNES_API_KEY",
        "MISTRAL_API_KEY",
        "STEPFUN_API_KEY",
        "ANTIGRAVITY_CREDENTIALS",
        "CLAUDE_ACCESS_TOKEN",
        "SAKANA_API_KEY",
        "OPENROUTER_API_KEY",
        "KIMI_API_KEY",
        "QWEN_TOKEN_PLAN_API_KEY",
    ]
    for var in required_vars:
        monkeypatch.setenv(var, "mock-secret-key-value")
    # COMMANDCODE_CREDENTIALS is a JSON blob (auth.json contents) -- the simple
    # mock-secret-key-value for the other vars would fail parse_commandcode_credentials
    # (which needs valid JSON to extract the apiKey). Override AFTER the loop.
    monkeypatch.setenv("COMMANDCODE_CREDENTIALS", '{"apiKey":"mock-cc-key","userId":"mock-uid"}')
    config = load_config(Path("openfusion.yaml"))
    assert config.strategy == Strategy.PANEL
    assert len(config.panel) == 8
    labels = [m.label for m in config.panel]
    assert "codex" not in labels

    assert config.judge is not None
    assert config.judge.model == "qwen3.8-max-preview"
    assert config.judge.transport == JudgeTransport.CHAT_COMPLETIONS
    assert config.judge.omp_provider is None
    # Panel's claude member resolves its bearer credential live via omp
    # (static CLAUDE_ACCESS_TOKEN is fallback-only); confirm the field made it through.
    panel_by_label = {m.label: m for m in config.panel}
    assert panel_by_label["claude"].omp_provider == "anthropic"
    assert panel_by_label["kimi-highspeed"].omp_provider == "kimi-code"
    assert panel_by_label["qwen37"].model == "qwen3.7-plus"
    # Two-layer 1M MoA structure
    # L1 = 1M-context models (deepseek, xiaomi, MiniMax-M3, gemini-3.6-flash,
    # kimi-for-coding-highspeed, qwen3.7-plus)
    assert [m.model for m in config.layer1_panel] == [
        "deepseek/deepseek-v4-pro",
        "xiaomi/mimo-v2.5-pro",
        "MiniMax-M3",
        "gemini-3.6-flash",
        "kimi-for-coding-highspeed",
        "qwen3.7-plus",
    ]
    # L2 = refiner models (glm, claude via anthropic_oauth, fugu-ultra via
    # openai_responses, kimi-k3 via Kimi Coding API)
    assert [m.model for m in config.layer2_panel] == [
        "glm-5.2",
        "claude-sonnet-5",
        "fugu-ultra",
        "kimi-k3",
    ]
    l2_by_label = {m.label: m for m in config.layer2_panel}
    assert l2_by_label["l2-claude"].auth_type == AuthType.ANTHROPIC_OAUTH
    assert l2_by_label["l2-claude"].omp_provider == "anthropic"
    assert l2_by_label["l2-fugu-ultra"].auth_type == AuthType.OPENAI_RESPONSES
    assert l2_by_label["l2-fugu-ultra"].base_url == "https://api.sakana.ai/v1"
    assert l2_by_label["l2-kimi"].auth_type == AuthType.API_KEY
    assert l2_by_label["l2-kimi"].omp_provider == "kimi-code"
    assert (
        l2_by_label["l2-kimi"].base_url
        == "https://api.kimi.com/coding/v1"
    )
    assert config.cost_controls.panel_max_tokens == 65536
    assert config.cost_controls.judge_max_tokens == 65536


def _member(
    model: str, auth_type: AuthType = AuthType.API_KEY, tier: int | None = None
) -> PanelMember:
    return PanelMember(
        base_url="https://mock/v1",
        api_key="k",
        model=model,
        auth_type=auth_type,
        tier=tier,
    )


def _parallel_cfg(panel: list[PanelMember], judge: JudgeConfig | None = None) -> OpenFusionConfig:
    return OpenFusionConfig(strategy=Strategy.PARALLEL, panel=panel, judge=judge)


def test_fusion_model_strategies_keys() -> None:
    assert "OpenFusion 1M MoA" in FUSION_MODEL_STRATEGIES
    assert "OpenFusion Parallel" in FUSION_MODEL_STRATEGIES
    assert "OpenFusion Cascade" in FUSION_MODEL_STRATEGIES
    assert FUSION_MODEL_STRATEGIES["OpenFusion Parallel"] == Strategy.PARALLEL
    assert FUSION_MODEL_STRATEGIES["OpenFusion Cascade"] == Strategy.CASCADE


def test_strategy_enum_has_parallel_and_cascade() -> None:
    assert Strategy.PARALLEL == "parallel"
    assert Strategy.CASCADE == "cascade"


def test_from_member_api_key() -> None:
    m = _member("gpt-4o", AuthType.API_KEY)
    j = JudgeConfig.from_member(m)
    assert j.model == "gpt-4o"
    assert j.transport == JudgeTransport.CHAT_COMPLETIONS


def test_from_member_anthropic_oauth() -> None:
    m = _member("claude-3", AuthType.ANTHROPIC_OAUTH)
    j = JudgeConfig.from_member(m)
    assert j.transport == JudgeTransport.ANTHROPIC


def test_from_member_antigravity_oauth() -> None:
    m = _member("gemini-3", AuthType.ANTIGRAVITY_OAUTH)
    j = JudgeConfig.from_member(m)
    assert j.transport == JudgeTransport.ANTIGRAVITY


def test_from_member_codex_oauth() -> None:
    m = _member("codex", AuthType.OPENAI_CODEX_OAUTH)
    j = JudgeConfig.from_member(m)
    assert j.transport == JudgeTransport.OPENAI_CODEX_RESPONSES


def test_resolve_strategy_config_positional_tiers() -> None:
    """No tier set → positional; last member becomes judge."""
    cfg = _parallel_cfg([_member("m1"), _member("m2"), _member("m3")])
    out = resolve_strategy_config(cfg)
    assert out.judge is not None
    assert out.judge.model == "m3"


def test_resolve_strategy_config_explicit_tiers() -> None:
    """Explicit tiers: highest-tier member wins."""
    cfg = _parallel_cfg(
        [
            _member("m1", tier=1),
            _member("m3", tier=3),
            _member("m2", tier=2),
        ]
    )
    out = resolve_strategy_config(cfg)
    assert out.judge is not None
    assert out.judge.model == "m3"


def test_resolve_strategy_config_top_tie_first_wins() -> None:
    """When two members share the highest tier, the first-listed wins."""
    cfg = _parallel_cfg(
        [
            _member("m1", tier=2),
            _member("m2", tier=2),
        ]
    )
    out = resolve_strategy_config(cfg)
    assert out.judge is not None
    assert out.judge.model == "m1"


def test_resolve_strategy_config_mixed_tier_raises() -> None:
    """Mixed explicit/positional tier config must raise ValueError."""
    cfg = _parallel_cfg([_member("m1", tier=1), _member("m2")])
    with pytest.raises(ValueError, match="Mixed tier"):
        resolve_strategy_config(cfg)


def test_resolve_strategy_config_explicit_judge_wins() -> None:
    """An explicitly configured judge bypasses auto-derivation."""
    explicit = JudgeConfig(base_url="https://j/v1", api_key="jk", model="explicit-judge")
    cfg = _parallel_cfg([_member("m1"), _member("m2")], judge=explicit)
    out = resolve_strategy_config(cfg)
    assert out.judge.model == "explicit-judge"


def test_resolve_strategy_config_noop_for_panel() -> None:
    """PANEL strategy: resolve_strategy_config returns cfg unchanged."""
    cfg = OpenFusionConfig(strategy=Strategy.PANEL, panel=[_member("m1")])
    out = resolve_strategy_config(cfg)
    assert out.judge is None


def test_quorum_defaults_disabled() -> None:
    cfg = OpenFusionConfig()
    assert cfg.quorum.min_members == 0
    assert cfg.quorum.grace_seconds == 0.0


def test_quorum_parses_from_dict() -> None:
    cfg = OpenFusionConfig.model_validate({"quorum": {"min_members": 2, "grace_seconds": 5.0}})
    assert cfg.quorum.min_members == 2
    assert cfg.quorum.grace_seconds == 5.0


def test_parse_tiered_names() -> None:
    assert parse_tiered_fusion_model("parallel3") == (Strategy.PARALLEL, 3)
    assert parse_tiered_fusion_model("cascade1") == (Strategy.CASCADE, 1)
    assert parse_tiered_fusion_model("PARALLEL2") == (Strategy.PARALLEL, 2)
    assert parse_tiered_fusion_model("Cascade10") == (Strategy.CASCADE, 10)
    # Range validation is apply_tiered_fusion's job — parse still accepts 0.
    assert parse_tiered_fusion_model("parallel0") == (Strategy.PARALLEL, 0)


def test_parse_tiered_names_rejects_non_matches() -> None:
    for name in (
        "parallel",
        "cascade",
        "parallel1x",
        "x-cascade2",
        "openfusion",
        "OpenFusion Parallel",
        "gpt-4o",
        "",
    ):
        assert parse_tiered_fusion_model(name) is None


def test_judge_from_commandcode_member_round_trips_auth() -> None:
    member = PanelMember(
        base_url="https://api.commandcode.ai",
        api_key='{"apiKey":"blob","userId":"u"}',
        model="deepseek/deepseek-v4-pro",
        label="deepseek",
        auth_type=AuthType.COMMANDCODE_OAUTH,
    )
    judge = JudgeConfig.from_member(member)
    assert judge.transport == JudgeTransport.COMMANDCODE
    # as_member must restore the auth_type so UpstreamClient dispatches to the
    # CommandCode OAuth path (credential-blob parsing) instead of plain bearer.
    assert judge.as_member().auth_type == AuthType.COMMANDCODE_OAUTH


def _tiered_base_cfg(n: int = 6, tiers: list[int] | None = None) -> OpenFusionConfig:
    return OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[_member(f"m{i}", tier=None if tiers is None else tiers[i]) for i in range(n)],
        judge=JudgeConfig(base_url="https://mock/v1", api_key="jk", model="yaml-judge"),
    )


def test_apply_tiered_fusion_trims_and_forces_judge() -> None:
    cfg = _tiered_base_cfg()
    out = apply_tiered_fusion(cfg, Strategy.PARALLEL, 2, "parallel2")
    assert out.strategy == Strategy.PARALLEL
    assert [m.model for m in out.panel] == ["m0", "m1", "m2"]
    assert out.judge is not None
    assert out.judge.model == "m2"  # yaml judge overridden by the suffix
    assert out.fusion_model_name == "parallel2"
    assert out.fusion_display_name == "parallel2"
    assert len(cfg.panel) == 6  # original untouched


def test_apply_tiered_fusion_rejects_out_of_range() -> None:
    cfg = _tiered_base_cfg()
    for bad in (0, 6, 99):
        with pytest.raises(ValueError, match="parallel1..parallel5"):
            apply_tiered_fusion(cfg, Strategy.PARALLEL, bad, f"parallel{bad}")


def test_apply_tiered_fusion_honors_explicit_tiers() -> None:
    # Config order m0,m1,m2 but explicit tiers 3,1,2 → tier order m1,m2,m0.
    cfg = _tiered_base_cfg(n=3, tiers=[3, 1, 2])
    out = apply_tiered_fusion(cfg, Strategy.CASCADE, 1, "cascade1")
    assert [m.model for m in out.panel] == ["m1", "m2"]
    assert out.judge is not None and out.judge.model == "m2"


def test_apply_tiered_fusion_commandcode_top_gets_commandcode_judge() -> None:
    cfg = _tiered_base_cfg(n=4)
    cc = _member("deepseek/deepseek-v4-pro", auth_type=AuthType.COMMANDCODE_OAUTH)
    cfg = cfg.model_copy(update={"panel": [*cfg.panel[:3], cc]})
    out = apply_tiered_fusion(cfg, Strategy.PARALLEL, 3, "parallel3")
    assert out.judge is not None
    assert out.judge.transport == JudgeTransport.COMMANDCODE
