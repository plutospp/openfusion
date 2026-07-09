"""Tiered fusion model names: /v1/models listing and request validation."""

from __future__ import annotations

from collections.abc import AsyncIterator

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
from openfusion.server import create_app


def _member(name: str) -> PanelMember:
    return PanelMember(
        base_url="https://mock.upstream/v1", api_key="key", model=name, label=name
    )


def _six_member_config() -> OpenFusionConfig:
    return OpenFusionConfig(
        strategy=Strategy.PANEL,
        panel=[_member(f"m{i}") for i in range(6)],
        judge=JudgeConfig(
            base_url="https://mock.upstream/v1", api_key="jk", model="judge-model"
        ),
        pass_through=PassThroughConfig(
            base_url="https://mock.upstream/v1", api_key="pk", model="pass-model"
        ),
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=15),
    )


@pytest.fixture
async def six_client() -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=create_app(_six_member_config()))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.mark.asyncio
async def test_models_lists_tiered_names(six_client: httpx.AsyncClient) -> None:
    resp = await six_client.get("/v1/models")
    assert resp.status_code == 200
    ids = {m["id"] for m in resp.json()["data"]}
    for n in range(1, 6):
        assert f"parallel{n}" in ids
        assert f"cascade{n}" in ids
    assert "parallel0" not in ids
    assert "parallel6" not in ids


@pytest.mark.asyncio
async def test_models_omits_tiered_names_for_single_member_panel(
    client: httpx.AsyncClient,
) -> None:
    # conftest `client` fixture: 1-member panel → no valid tiered names.
    resp = await client.get("/v1/models")
    ids = {m["id"] for m in resp.json()["data"]}
    assert not any(i.startswith(("parallel", "cascade")) for i in ids)


@pytest.mark.asyncio
async def test_out_of_range_tiered_request_is_400(six_client: httpx.AsyncClient) -> None:
    for bad in ("parallel9", "parallel0", "cascade0", "cascade42"):
        resp = await six_client.post(
            "/v1/chat/completions",
            json={"model": bad, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 400, f"{bad}: {resp.text}"
        assert "parallel1..parallel5" in resp.text
