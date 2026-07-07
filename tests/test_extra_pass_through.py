"""Tests for the extra_pass_through config feature."""

from __future__ import annotations

import httpx
import pytest

from openfusion.config import (
    JudgeConfig,
    OpenFusionConfig,
    PanelMember,
    PassThroughConfig,
    Strategy,
    TimeoutsConfig,
)

EXTRA_MEMBERS = [
    PanelMember(
        base_url="https://api.anthropic.com",
        api_key="fake-access-token",
        model="claude-sonnet-5",
        label="claude-sonnet-5",
        auth_type="anthropic_oauth",
    ),
    PanelMember(
        base_url="https://api.anthropic.com",
        api_key="fake-access-token",
        model="claude-opus-4-8",
        label="claude-opus-4-8",
        auth_type="anthropic_oauth",
    ),
]


@pytest.fixture
def test_config() -> OpenFusionConfig:
    """Override conftest test_config to include extra_pass_through members."""
    return OpenFusionConfig(
        strategy=Strategy.SELF_FUSION,
        panel=[
            PanelMember(
                base_url="https://mock.upstream/v1",
                api_key="panel-key",
                model="test-model-a",
                label="panel-a",
            ),
            PanelMember(
                base_url="https://mock.upstream/v1",
                api_key="panel-key",
                model="test-model-b",
                label="panel-b",
            ),
        ],
        judge=JudgeConfig(
            base_url="https://mock.upstream/v1",
            api_key="judge-key",
            model="judge-model",
        ),
        pass_through=PassThroughConfig(
            base_url="https://mock.upstream/v1",
            api_key="pass-key",
            model="pass-model",
        ),
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=15),
        extra_pass_through=EXTRA_MEMBERS,
    )


# ---------------------------------------------------------------------------
# Unit tests — pass_through_members()
# ---------------------------------------------------------------------------


def test_extra_pass_through_in_pass_through_members(
    test_config: OpenFusionConfig,
) -> None:
    """Both extra_pass_through models must appear in the pass_through_members index."""
    members = test_config.pass_through_members()
    assert "claude-sonnet-5" in members, "claude-sonnet-5 missing from pass_through_members"
    assert "claude-opus-4-8" in members, "claude-opus-4-8 missing from pass_through_members"


def test_extra_pass_through_member_attrs(test_config: OpenFusionConfig) -> None:
    """Extra pass-through member attributes are preserved unchanged."""
    members = test_config.pass_through_members()
    sonnet = members["claude-sonnet-5"]
    assert sonnet.auth_type == "anthropic_oauth"
    assert sonnet.base_url == "https://api.anthropic.com"
    assert sonnet.api_key == "fake-access-token"


def test_extra_pass_through_not_in_panel(test_config: OpenFusionConfig) -> None:
    """extra_pass_through members must NOT appear in the fusion panel list."""
    panel_models = {m.model for m in test_config.panel}
    assert "claude-sonnet-5" not in panel_models
    assert "claude-opus-4-8" not in panel_models
    assert len(test_config.panel) == 2, "panel length must be unchanged"


def test_extra_pass_through_lower_priority_than_panel() -> None:
    """add() skips duplicates: a panel model re-added via extra_pass_through keeps
    its original entry (panel wins, extra_pass_through is lowest priority)."""
    cfg = OpenFusionConfig(
        strategy=Strategy.SELF_FUSION,
        panel=[
            PanelMember(
                base_url="https://mock.upstream/v1",
                api_key="panel-key",
                model="claude-sonnet-5",
                label="panel-label",
            )
        ],
        pass_through=PassThroughConfig(
            base_url="https://mock.upstream/v1",
            api_key="pass-key",
            model="pass-model",
        ),
        extra_pass_through=[
            PanelMember(
                base_url="https://api.anthropic.com",
                api_key="different-key",
                model="claude-sonnet-5",
                label="extra-label",
                auth_type="anthropic_oauth",
            )
        ],
    )
    members = cfg.pass_through_members()
    # Panel entry wins — label and base_url come from panel, not extra_pass_through
    assert members["claude-sonnet-5"].label == "panel-label"
    assert members["claude-sonnet-5"].base_url == "https://mock.upstream/v1"


# ---------------------------------------------------------------------------
# HTTP tests — /v1/models (uses inherited conftest `client` fixture)
# ---------------------------------------------------------------------------


async def test_extra_pass_through_in_models_list(client: httpx.AsyncClient) -> None:
    """/v1/models must list both extra_pass_through models."""
    response = await client.get("/v1/models")
    assert response.status_code == 200
    ids = {item["id"] for item in response.json()["data"]}
    assert "claude-sonnet-5" in ids, "claude-sonnet-5 missing from /v1/models"
    assert "claude-opus-4-8" in ids, "claude-opus-4-8 missing from /v1/models"


async def test_extra_pass_through_owned_by_pass_through(
    client: httpx.AsyncClient,
) -> None:
    """/v1/models must report owned_by='pass-through' for extra_pass_through entries."""
    response = await client.get("/v1/models")
    assert response.status_code == 200
    by_id = {item["id"]: item for item in response.json()["data"]}
    assert by_id["claude-sonnet-5"]["owned_by"] == "pass-through"
    assert by_id["claude-opus-4-8"]["owned_by"] == "pass-through"


async def test_panel_entries_unchanged_in_models(
    client: httpx.AsyncClient,
    test_config: OpenFusionConfig,
) -> None:
    """Adding extra_pass_through must not change the number of panel entries."""
    assert len(test_config.panel) == 2
    response = await client.get("/v1/models")
    assert response.status_code == 200
    panel_entries = [
        item for item in response.json()["data"] if item.get("owned_by") == "panel"
    ]
    assert len(panel_entries) == 2
