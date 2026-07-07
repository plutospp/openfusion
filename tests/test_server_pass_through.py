"""Server pass-through tests."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest

from openfusion.config import (
    Aggregator,
    CostControlsConfig,
    JudgeConfig,
    OpenFusionConfig,
    PanelMember,
    PassThroughConfig,
    SelfFusionConfig,
    Strategy,
    TimeoutsConfig,
)
from openfusion.server import create_app


async def test_non_fusion_model_passes_through(client: httpx.AsyncClient, mock_router) -> None:
    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "solo",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "solo answer"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )
    )

    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": "pass-model",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "solo answer"


async def test_tool_calls_fused_via_judge(client: httpx.AsyncClient, mock_router) -> None:
    """Tool-carrying requests go through fusion; the judge outputs <tool_call> tags."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"<tool_call>"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"{\\"name\\":\\"lookup\\",\\"arguments\\":{}}"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"</tool_call>"}}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                'data: [DONE]\n\n'
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]},
        )

    route = mock_router.post("https://mock.upstream/v1/chat/completions").mock(side_effect=handler)

    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": "openfusion",
            "messages": [{"role": "user", "content": "use a tool"}],
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
        },
    )

    assert response.status_code == 200
    assert route.called
    body = response.json()
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "lookup"


async def test_followup_tool_turn_passes_through_to_single_model(
    test_config: OpenFusionConfig, mock_router: Any
) -> None:
    """Regression: a follow-up turn carrying assistant tool_calls + a
    role:tool result must NOT re-enter MoA. Otherwise the judge would
    see the tool result and re-emit another tool call, looping forever.
    The narrow _messages_contain_tool_history() check in server.py routes
    this to pass-through (cfg.pass_through, single model)."""

    panel_calls: list[dict[str, Any]] = []
    pass_through_calls: list[dict[str, Any]] = []

    def judge_handler(request: httpx.Request) -> httpx.Response:
        panel_calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "judge"}}]},
        )

    def pass_through_handler(request: httpx.Request) -> httpx.Response:
        pass_through_calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "followup",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "post-tool synthesis",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    # Build a custom config with distinct URLs so we can assert routing.
    distinct_config = OpenFusionConfig(
        strategy=Strategy.SELF_FUSION,
        self_fusion=SelfFusionConfig(n=1),
        panel=[
            PanelMember(
                base_url="https://mock.panel/v1",
                api_key="k",
                model="m",
                label="p",
            )
        ],
        judge=JudgeConfig(
            base_url="https://mock.judge/v1",
            api_key="k",
            model="judge",
        ),
        pass_through=PassThroughConfig(
            base_url="https://mock.passthrough/v1",
            api_key="k",
            model="pt",
        ),
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=15),
    )
    app = create_app(distinct_config)
    mock_router.post(distinct_config.pass_through.base_url + "/chat/completions").mock(
        side_effect=pass_through_handler
    )
    mock_router.post(distinct_config.judge.base_url + "/chat/completions").mock(
        side_effect=judge_handler
    )
    mock_router.post(distinct_config.panel[0].base_url + "/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "panel"}}]},
        )
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
        response = await http_client.post(
            "/v1/chat/completions",
            json={
                "model": "openfusion",
                "messages": [
                    {"role": "user", "content": "call lookup"},
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_test",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": "{}"},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_test",
                        "content": "tool result",
                    },
                ],
            },
        )
    await app.state.upstream_client.aclose()

    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "post-tool synthesis"
    assert len(pass_through_calls) == 1, "expected exactly one pass-through call"
    assert len(panel_calls) == 0, (
        f"follow-up turn must NOT re-enter MoA; got {len(panel_calls)} judge call(s)"
    )


async def test_initial_tools_request_still_fuses_via_judge(
    test_config: OpenFusionConfig, mock_router: Any
) -> None:
    """Regression: an initial request with a bare `tools` field (no
    message history) MUST still go through MoA. The narrow check in
    server.py intentionally only catches the follow-up case (assistant
    tool_calls / role:tool in messages), not the initial `tools` field,
    which is required for the judge to synthesize the first tool call."""

    def judge_synth_handler(request: httpx.Request) -> httpx.Response:
        # Build each SSE line as a separate json.dumps call and join. Avoids
        # hand-escaping pitfalls where `"` in a Python literal would be
        # interpreted by Python, not by JSON.
        tool_call_payload = json.dumps({"name": "lookup", "arguments": {"q": "x"}})
        delta_lines = [
            json.dumps(
                {"choices": [{"delta": {"content": "calling: "}, "finish_reason": None}]}
            ),
            json.dumps(
                {
                    "choices": [
                        {
                            "delta": {
                                "content": (
                                    "<tool_call>" + tool_call_payload + "</tool_call>"
                                )
                            },
                            "finish_reason": None,
                        }
                    ]
                }
            ),
            json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        ]
        sse = "".join("data: " + line + "\n\n" for line in delta_lines) + "data: [DONE]\n\n"
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    def panel_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "p"}}]},
        )

    def pass_through_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "pt"}}]},
        )

    distinct_config = OpenFusionConfig(
        strategy=Strategy.SELF_FUSION,
        self_fusion=SelfFusionConfig(n=1),
        panel=[
            PanelMember(
                base_url="https://mock.panel/v1",
                api_key="k",
                model="m",
                label="p",
            )
        ],
        judge=JudgeConfig(
            base_url="https://mock.judge/v1",
            api_key="k",
            model="judge",
        ),
        pass_through=PassThroughConfig(
            base_url="https://mock.passthrough/v1",
            api_key="k",
            model="pt",
        ),
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=15),
    )
    app = create_app(distinct_config)
    judge_route = mock_router.post(distinct_config.judge.base_url + "/chat/completions").mock(
        side_effect=judge_synth_handler
    )
    mock_router.post(distinct_config.pass_through.base_url + "/chat/completions").mock(
        side_effect=pass_through_handler
    )
    mock_router.post(distinct_config.panel[0].base_url + "/chat/completions").mock(
        side_effect=panel_handler
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
        response = await http_client.post(
            "/v1/chat/completions",
            json={
                "model": "openfusion",
                "messages": [{"role": "user", "content": "use a tool"}],
                "tools": [{"type": "function", "function": {"name": "lookup"}}],
            },
        )
    await app.state.upstream_client.aclose()

    assert response.status_code == 200
    assert judge_route.called, "initial `tools` request must hit the judge for fusion"


async def test_pass_through_injects_token_limit_and_logs_usage(
    test_config: OpenFusionConfig,
    mock_router,
    caplog,
) -> None:
    test_config.cost_controls = CostControlsConfig(pass_through_max_tokens=5)
    app = create_app(test_config)

    def upstream_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["max_tokens"] == 5
        assert payload["messages"][0]["content"] == "secret prompt"
        return httpx.Response(
            200,
            json={
                "id": "solo",
                "object": "chat.completion",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            },
        )

    mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        side_effect=upstream_handler
    )
    caplog.set_level(logging.INFO, logger="openfusion.upstream")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
        response = await http_client.post(
            "/v1/chat/completions",
            json={
                "model": "pass-model",
                "messages": [{"role": "user", "content": "secret prompt"}],
            },
        )
    await app.state.upstream_client.aclose()

    assert response.status_code == 200
    log_output = "\n".join(record.getMessage() for record in caplog.records)
    assert '"phase": "pass_through"' in log_output
    assert '"total_tokens": 3' in log_output
    assert "secret prompt" not in log_output


async def test_pass_through_rejects_over_limit(
    test_config: OpenFusionConfig,
    mock_router,
) -> None:
    test_config.cost_controls = CostControlsConfig(pass_through_max_tokens=5)
    app = create_app(test_config)
    route = mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": []})
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
        response = await http_client.post(
            "/v1/chat/completions",
            json={
                "model": "pass-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 6,
            },
        )
    await app.state.upstream_client.aclose()

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "max_tokens_exceeds_limit"
    assert not route.called


async def test_rejects_invalid_max_tokens(
    client: httpx.AsyncClient,
    mock_router,
) -> None:
    route = mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": []})
    )

    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": "pass-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 0,
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_max_tokens"
    assert not route.called


async def test_openfusion_rejects_judge_over_limit(
    test_config: OpenFusionConfig,
    mock_router,
) -> None:
    test_config.cost_controls = CostControlsConfig(judge_max_tokens=5)
    app = create_app(test_config)
    route = mock_router.post("https://mock.upstream/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": []})
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
        response = await http_client.post(
            "/v1/chat/completions",
            json={
                "model": "openfusion",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 6,
            },
        )
    await app.state.upstream_client.aclose()

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "max_tokens_exceeds_limit"
    assert not route.called


async def test_panel_member_model_routes_to_its_own_upstream(
    mock_router,
) -> None:
    """A panel member's model id is addressable through the openfusion URL
    and must hit THAT member's base_url/api_key, not `pass_through`'s.

    This is the 'wire all panel models with the same URL' capability:
    every model referenced by the panel (SingleLayer `panel`, MoA
    `layer1_panel`, MoA `layer2_panel`, judge, compressor, pass_through)
    is reachable by addressing it directly through the openfusion URL,
    which forwards each request to its real upstream.
    """
    panel_member_calls: list[dict[str, Any]] = []
    pass_through_calls: list[dict[str, Any]] = []

    distinct_config = OpenFusionConfig(
        strategy=Strategy.PANEL,
        aggregator=Aggregator.JUDGE,
        panel=[
            PanelMember(
                base_url="https://mock.panel-minimax/v1",
                api_key="minimax-key",
                model="MiniMax-M3",
                label="minimax",
            ),
            PanelMember(
                base_url="https://mock.panel-zai/v1",
                api_key="zai-key",
                model="glm-4.7",
                label="zai_glm",
            ),
        ],
        layer1_panel=[
            PanelMember(
                base_url="https://mock.layer1/v1",
                api_key="layer1-key",
                model="gemini-3.1-pro-preview",
                label="layer1-gemini",
                max_input_tokens=1048576,
            ),
        ],
        layer2_panel=[
            PanelMember(
                base_url="https://mock.layer2-zai/v1",
                api_key="zai-key",
                model="glm-4.7-layer2",
                label="layer2-zai-glm",
                max_input_tokens=200000,
            ),
        ],
        judge=JudgeConfig(
            base_url="https://mock.judge-zai/v1",
            api_key="zai-judge-key",
            model="glm-5.2",
        ),
        pass_through=PassThroughConfig(
            base_url="https://mock.pass-through/v1",
            api_key="pass-through-key",
            model="pass-through-model",
        ),
        timeouts=TimeoutsConfig(member_seconds=5, judge_seconds=5, total_seconds=15),
    )
    app = create_app(distinct_config)

    def panel_handler(request: httpx.Request) -> httpx.Response:
        panel_member_calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "panel-ok"}}]},
        )

    def layer1_handler(request: httpx.Request) -> httpx.Response:
        panel_member_calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "layer1-ok"}}]},
        )

    def layer2_handler(request: httpx.Request) -> httpx.Response:
        panel_member_calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "layer2-ok"}}]},
        )

    def pass_through_handler(request: httpx.Request) -> httpx.Response:
        pass_through_calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "pt-ok"}}]},
        )

    mock_router.post("https://mock.panel-minimax/v1/chat/completions").mock(
        side_effect=panel_handler
    )
    mock_router.post("https://mock.layer1/v1/chat/completions").mock(
        side_effect=layer1_handler
    )
    mock_router.post("https://mock.layer2-zai/v1/chat/completions").mock(
        side_effect=layer2_handler
    )

    mock_router.post("https://mock.pass-through/v1/chat/completions").mock(
        side_effect=pass_through_handler
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
        # Direct address: `model: MiniMax-M3` must hit the minimax URL,
        # NOT the configured pass_through URL.
        minimax_resp = await http_client.post(
            "/v1/chat/completions",
            json={
                "model": "MiniMax-M3",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        # MoA layer1 member is reachable by its model id too.
        layer1_resp = await http_client.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-3.1-pro-preview",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        # MoA layer2 member.
        layer2_resp = await http_client.post(
            "/v1/chat/completions",
            json={
                "model": "glm-4.7-layer2",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        # Unknown model id falls back to the configured pass_through.
        fallback_resp = await http_client.post(
            "/v1/chat/completions",
            json={
                "model": "totally-unknown-model",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
    await app.state.upstream_client.aclose()

    assert minimax_resp.status_code == 200
    assert minimax_resp.json()["choices"][0]["message"]["content"] == "panel-ok"
    assert layer1_resp.status_code == 200
    assert layer1_resp.json()["choices"][0]["message"]["content"] == "layer1-ok"
    assert layer2_resp.status_code == 200
    assert layer2_resp.json()["choices"][0]["message"]["content"] == "layer2-ok"
    assert fallback_resp.status_code == 200
    assert fallback_resp.json()["choices"][0]["message"]["content"] == "pt-ok"

    # Unknown model id falls back to the configured pass_through URL.
    assert len(pass_through_calls) == 1, (
        "unknown model id should fall back to the configured pass_through"
    )
    assert pass_through_calls[0]["model"] == "pass-through-model"

    # Each known member routed to its own base_url — none of the panel,
    # layer1, or layer2 calls leaked to the pass_through URL.
    assert len(panel_member_calls) == 3
    routed_to = {call["model"] for call in panel_member_calls}
    assert routed_to == {"MiniMax-M3", "gemini-3.1-pro-preview", "glm-4.7-layer2"}
