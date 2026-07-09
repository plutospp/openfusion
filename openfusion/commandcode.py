"""CommandCode transport: OpenAI ↔ CommandCode ``/alpha/generate`` adapters.

CommandCode speaks a custom ``POST /alpha/generate`` endpoint (NOT OpenAI-compatible).
The request is an envelope (``{config, memory, taste, skills, params, threadId}``);
the response is newline-delimited JSON events (``text-delta``, ``reasoning-*``,
``tool-call``, ``finish``, ``error``). This module converts OpenAI-format requests to
the CC envelope and CC events back to OpenAI-format chunks/responses, mirroring how
``auth.py`` adapts the Anthropic / Antigravity / Codex upstreams.

Pass-through only: CommandCode members live in ``extra_pass_through`` and are addressed
by model id. They never participate in the fusion panel/layer/judge path.
"""

from __future__ import annotations
import json
import uuid
from typing import Any

from openfusion.errors import UpstreamError

# Mirror of pi-commandcode-provider core.ts.
COMMAND_CODE_DEFAULT_API_BASE = "https://api.commandcode.ai"
COMMAND_CODE_CLI_VERSION = "0.29.0"
_COMMAND_CODE_DEFAULT_MAX_TOKENS = 64_000
_COMMAND_CODE_DEFAULT_TEMPERATURE = 0.3


def build_commandcode_headers(api_key: str) -> dict[str, str]:
    """Build the CommandCode request headers (core.ts lines 460-469).

    Drops the optional pi-context headers (``x-project-slug`` / ``x-taste-learning``):
    they carry pi-agent project/taste state openfusion does not have, and the
    completion path does not require them.
    """
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "x-command-code-version": COMMAND_CODE_CLI_VERSION,
        "x-cli-environment": "production",
        "x-co-flag": "false",
    }


def build_commandcode_request(
    *,
    model: str,
    messages: list[dict[str, Any]],
    system: str | None,
    tools: list[dict[str, Any]] | None,
    max_tokens: int | None,
    temperature: float | None,
    thread_id: str | None = None,
) -> dict[str, Any]:
    """Build the CommandCode ``/alpha/generate`` envelope (core.ts lines 424-449).

    ``workingDir`` is an empty string (pi-agent cwd context, unused by the completion
    path). ``threadId`` MUST be a canonical hyphenated UUID — the CC API rejects an
    empty string with ``Validation error: Invalid UUID at "threadId"`` (verified live).
    Defaults to a fresh ``uuid.uuid4()`` per call; pass ``thread_id`` to override
    (e.g. for request-sticky sessions). ``stream`` is always True: CC always streams
    upstream; non-streaming callers get an aggregated response.
    """
    return {
        "config": {
            "workingDir": "",
            "date": "",
            "environment": "",
            "structure": [],
            "isGitRepo": False,
            "currentBranch": "",
            "mainBranch": "",
            "gitStatus": "",
            "recentCommits": [],
        },
        "memory": None,
        "taste": None,
        "skills": None,
        "params": {
            "model": model,
            "messages": openai_messages_to_commandcode(messages),
            "tools": openai_tools_to_commandcode(tools),
            "system": system or "",
            "max_tokens": max_tokens or _COMMAND_CODE_DEFAULT_MAX_TOKENS,
            "temperature": (
                temperature if temperature is not None else _COMMAND_CODE_DEFAULT_TEMPERATURE
            ),
            "stream": True,
        },
        "threadId": thread_id or str(uuid.uuid4()),
    }


def _parse_tool_arguments(arguments: Any) -> dict[str, Any]:
    """OpenAI ships ``arguments`` as a JSON string; CC wants a parsed object.

    Falls back to ``{}`` on parse failure (CC requires an object).
    """
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except (json.JSONDecodeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _assistant_text_parts(content: Any) -> list[dict[str, Any]]:
    """Flatten an OpenAI assistant ``content`` (string or text-part list) to CC text parts."""
    parts: list[dict[str, Any]] = []
    if isinstance(content, str):
        if content:
            parts.append({"type": "text", "text": content})
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if text:
                    parts.append({"type": "text", "text": str(text)})
    return parts


def openai_messages_to_commandcode(
    messages: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Convert OpenAI chat messages to the CommandCode message shape.

    Port of the *target shape* from ``converters.ts:messagesToCC`` (lines 213-263),
    fed from OpenAI input rather than pi's internal shape. OpenAI ``system`` messages
    are stripped upstream by ``extract_system_from_openai`` (already called in
    dispatch) and never reach this converter.

    Mapping:
      - OpenAI ``{role:"user", content}`` → CC ``{role:"user", content}``
        (content passed through as-is — string or list of text parts).
      - OpenAI ``{role:"assistant", content, tool_calls}`` →
        CC ``{role:"assistant", content: [<text parts> + <tool-call parts>]}``.
        ``tool_calls[i].function.arguments`` (a JSON string) becomes a parsed object.
      - OpenAI ``{role:"tool", tool_call_id, content}`` →
        CC ``{role:"tool", content:[{type:"tool-result", toolCallId, toolName:"",
        output:{type:"text", value}}]}``. CC requires ``toolName`` but OpenAI tool
        messages don't carry it — empty string (backend matches on ``toolCallId``).
    """
    if not messages:
        return []
    out: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "user":
            content = message.get("content")
            if content is None:
                content = ""
            out.append({"role": "user", "content": content})
        elif role == "assistant":
            parts = _assistant_text_parts(message.get("content"))
            for tool_call in message.get("tool_calls") or []:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function")
                if not isinstance(function, dict):
                    continue  # malformed tool_calls entry — skip
                parts.append(
                    {
                        "type": "tool-call",
                        "toolCallId": str(tool_call.get("id") or ""),
                        "toolName": str(function.get("name") or ""),
                        "input": _parse_tool_arguments(function.get("arguments")),
                    }
                )
            out.append({"role": "assistant", "content": parts})
        elif role == "tool":
            content = message.get("content")
            out.append(
                {
                    "role": "tool",
                    "content": [
                        {
                            "type": "tool-result",
                            "toolCallId": str(message.get("tool_call_id") or ""),
                            "toolName": "",
                            "output": {
                                "type": "text",
                                "value": str(content) if content is not None else "",
                            },
                        }
                    ],
                }
            )
    return out


def openai_tools_to_commandcode(
    tools: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Convert OpenAI tool schemas to the CommandCode tool shape.

    Port of ``converters.ts:toolsToJson`` (lines 183-191), fed from OpenAI input:
    OpenAI ``{type:"function", function:{name, description, parameters}}`` →
    CC ``{type:"function", name, description, input_schema}``.
    """
    if not tools:
        return []
    out: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") != "function":
            continue
        function = tool.get("function")
        if not isinstance(function, dict):
            function = {}
        out.append(
            {
                "type": "function",
                "name": function.get("name", ""),
                "description": function.get("description", ""),
                "input_schema": function.get("parameters") or {},
            }
        )
    return out


def parse_commandcode_stream_line(line: str | None) -> dict[str, Any] | None:
    """Parse one CommandCode stream line into an event dict, or ``None`` to skip.

    Port of ``converters.ts:parseStreamEventLine`` (lines 265-277). Strips an optional
    ``data:`` prefix, skips empty lines / comments / ``event:`` lines / ``[DONE]``,
    and JSON-parses the rest. The real CC API and the TS mock both emit
    newline-delimited JSON; the ``data:`` prefix is optional, so both are handled.
    """
    trimmed = (line or "").strip()
    if not trimmed or trimmed.startswith(":") or trimmed.startswith("event:"):
        return None
    if trimmed.startswith("data:"):
        trimmed = trimmed[5:].strip()
    if not trimmed or trimmed == "[DONE]":
        return None
    try:
        parsed = json.loads(trimmed)
    except (json.JSONDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _map_commandcode_finish_reason(reason: Any) -> str:
    """Port of ``converters.ts:mapFinishReason`` (lines 279-290), mapped to OpenAI values."""
    if reason == "tool-calls":
        return "tool_calls"
    if reason in ("length", "max_tokens", "max-tokens", "max_output_tokens"):
        return "length"
    return "stop"


def _extract_finish_usage(event: dict[str, Any]) -> dict[str, int] | None:
    """Read ``totalUsage.{inputTokens,outputTokens}`` from a ``finish`` event → OpenAI usage."""
    total = event.get("totalUsage")
    if not isinstance(total, dict):
        return None
    usage: dict[str, int] = {}
    input_tokens = total.get("inputTokens")
    output_tokens = total.get("outputTokens")
    if isinstance(input_tokens, (int, float)) and not isinstance(input_tokens, bool):
        usage["prompt_tokens"] = int(input_tokens)
    if isinstance(output_tokens, (int, float)) and not isinstance(output_tokens, bool):
        usage["completion_tokens"] = int(output_tokens)
    if "prompt_tokens" in usage or "completion_tokens" in usage:
        usage["total_tokens"] = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
        return usage
    return None


class CommandCodeStreamNormalizer:
    """Convert one parsed CommandCode event to an OpenAI chunk, or ``None`` to skip.

    A callable class (not a plain function) because CC emits one event per tool call,
    each needing a distinct ``tool_calls[].index`` and a forced ``"tool_calls"`` finish
    reason at termination. ``_tool_index`` holds that state across chunks.

    Mirrors the structure of ``normalize_codex_stream_chunk`` (auth.py lines 559-600).
    """

    def __init__(self) -> None:
        self._tool_index = -1

    def __call__(self, event: dict[str, Any], model: str) -> dict[str, Any] | None:
        if not isinstance(event, dict):
            return None
        event_type = str(event.get("type") or "").strip()

        if event_type == "text-delta":
            text = str(event.get("text") or "")
            if not text:
                return None
            return {
                "choices": [
                    {"index": 0, "delta": {"content": text}, "finish_reason": None}
                ],
                "model": model,
            }

        # Reasoning events are dropped: pass-through + strip_thinking means reasoning
        # is not surfaced. (Surfacing it is out of scope for pass-through.)
        if event_type in ("reasoning-start", "reasoning-delta", "reasoning-end"):
            return None

        if event_type == "tool-call":
            self._tool_index += 1
            arguments = event.get("input")
            if not isinstance(arguments, dict):
                arguments = event.get("args")
            if not isinstance(arguments, dict):
                arguments = event.get("arguments")
            if not isinstance(arguments, dict):
                arguments = {}
            return {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": self._tool_index,
                                    "id": str(event.get("toolCallId") or ""),
                                    "type": "function",
                                    "function": {
                                        "name": str(event.get("toolName") or ""),
                                        "arguments": json.dumps(arguments),
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
                "model": model,
            }

        if event_type == "finish":
            finish_reason = _map_commandcode_finish_reason(event.get("finishReason"))
            # If any tool calls were emitted, OpenAI expects finish_reason="tool_calls".
            if self._tool_index >= 0:
                finish_reason = "tool_calls"
            result: dict[str, Any] = {
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": finish_reason}
                ],
                "model": model,
            }
            usage = _extract_finish_usage(event)
            if usage is not None:
                result["usage"] = usage
            return result

        if event_type == "error":
            # Error events must surface — do NOT swallow as None.
            error_field = event.get("error")
            message: str
            if isinstance(error_field, dict) and error_field.get("message"):
                message = str(error_field["message"])
            elif isinstance(error_field, str) and error_field:
                message = error_field
            else:
                message = "Command Code stream error"
            raise UpstreamError(message)

        return None


def normalize_commandcode_response(
    chunks: list[dict[str, Any]], model: str
) -> dict[str, Any]:
    """Aggregate a full CommandCode event list into one OpenAI ``chat.completion`` JSON.

    Mirror of ``normalize_codex_response`` (auth.py lines 603-653): concatenate
    ``text-delta`` texts, collect ``tool-call`` events into ``message.tool_calls``,
    and read finish + usage from the ``finish`` event.
    """
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    finish_reason = "stop"
    usage: dict[str, int] | None = None

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        event_type = str(chunk.get("type") or "").strip()
        if event_type == "error":
            # An error event mid-stream must surface, not become an empty
            # "successful" completion (HTTP 200 with an error body).
            error_field = chunk.get("error")
            if isinstance(error_field, dict) and error_field.get("message"):
                msg = str(error_field["message"])
            elif isinstance(error_field, str) and error_field:
                msg = error_field
            else:
                msg = "Command Code stream error"
            raise UpstreamError(msg)
        if event_type == "text-delta":
            delta = str(chunk.get("text") or "")
            if delta:
                text_parts.append(delta)
        elif event_type == "tool-call":
            arguments = chunk.get("input")
            if not isinstance(arguments, dict):
                arguments = chunk.get("args")
            if not isinstance(arguments, dict):
                arguments = chunk.get("arguments")
            if not isinstance(arguments, dict):
                arguments = {}
            tool_calls.append(
                {
                    "id": str(chunk.get("toolCallId") or ""),
                    "type": "function",
                    "function": {
                        "name": str(chunk.get("toolName") or ""),
                        "arguments": json.dumps(arguments),
                    },
                }
            )
        elif event_type == "finish":
            finish_reason = _map_commandcode_finish_reason(chunk.get("finishReason"))
            extracted = _extract_finish_usage(chunk)
            if extracted is not None:
                usage = extracted

    if tool_calls:
        finish_reason = "tool_calls"

    message: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
    if tool_calls:
        message["tool_calls"] = tool_calls

    result: dict[str, Any] = {
        "id": "",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {"index": 0, "message": message, "finish_reason": finish_reason}
        ],
    }
    if usage is not None:
        result["usage"] = usage
    return result
