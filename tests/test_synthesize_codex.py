"""Codex judge transport smoke for synthesize."""

from __future__ import annotations

import base64
import json

import pytest
from openfusion.config import JudgeConfig, JudgeTransport, OpenFusionConfig, Strategy
from openfusion.cost import CostControlsConfig
from openfusion.panel import MemberResponse, PanelResult
from openfusion.synthesize import synthesize


def _fake_codex_token(account_id: str = "account-1") -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"none"}').decode().rstrip("=")
    payload = base64.urlsafe_b64encode(
        json.dumps({"https://api.openai.com/auth": {"chatgpt_account_id": account_id}}).encode()
    ).decode().rstrip("=")
    return f"{header}.{payload}."


@pytest.mark.asyncio
async def test_synthesize_uses_codex_responses_transport() -> None:
    token = _fake_codex_token()
    config = OpenFusionConfig(
        strategy=Strategy.PANEL,
        judge=JudgeConfig(
            base_url="https://chatgpt.com/backend-api",
            api_key=token,
            model="gpt-5.5",
            transport=JudgeTransport.OPENAI_CODEX_RESPONSES,
        ),
        cost_controls=CostControlsConfig(judge_max_tokens=5),
    )
    panel = PanelResult(
        responses=[MemberResponse(label="a", content="first", model="m")]
    )

    captured: dict[str, object] = {}

    class FakeClient:
        async def codex_responses(self, url, headers, payload, *, timeout=None, label=None, phase=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["payload"] = payload
            captured["phase"] = phase

            async def stream():
                yield {"type": "response.output_text.delta", "delta": "hello ", "finish_reason": "stop"}
                yield {"type": "response.output_text.delta", "delta": "world", "finish_reason": "stop"}


            return stream()


    deltas = []
    async for delta, _usage, _finish in synthesize(
        request_body={"messages": [{"role": "user", "content": "hi"}]},
        panel=panel,
        config=config,
        client=FakeClient(),
    ):
        deltas.append(delta)

    assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses"
    assert captured["headers"]["Authorization"] == f"Bearer {token}"
    assert captured["headers"]["OpenAI-Beta"] == "responses=experimental"
    payload = captured["payload"]
    assert "input" in payload and "messages" not in payload
    assert "max_tokens" not in payload
    assert "temperature" not in payload
    assert payload["model"] == "gpt-5.5"
    assert deltas == ["hello ", "world"]
