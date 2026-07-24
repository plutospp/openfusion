"""OAuth transport helpers for Anthropic and Google Antigravity."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from typing import Any

import httpx

from openfusion.errors import UpstreamError


class OAuthTransportError(Exception):
    """Raised when OAuth request shaping fails."""


def _b64url_encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("utf-8").rstrip("=")


def build_anthropic_messages_request(
    *,
    model: str,
    messages: list[dict[str, Any]],
    system: str | list[dict[str, Any]] | None = None,
    max_tokens: int | None = None,
    stream: bool = False,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }
    if system:
        body["system"] = system
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    return body


_CLAUDE_CODE_AGENT_BETAS = [
    "claude-code-20250219",
    "oauth-2025-04-20",
    "interleaved-thinking-2025-05-14",
    "context-management-2025-06-27",
    "prompt-caching-scope-2026-01-05",
    "mid-conversation-system-2026-04-07",
    "advanced-tool-use-2025-11-20",
]


def build_anthropic_headers(access_token: str, betas: list[str] | None = None) -> dict[str, str]:
    """Build Anthropic Messages API headers shaped like Claude Code's OAuth fingerprint."""
    effective_betas = betas if betas is not None else _CLAUDE_CODE_AGENT_BETAS
    headers: dict[str, str] = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "anthropic-version": "2023-06-01",
        "anthropic-dangerous-direct-browser-access": "true",
        "x-app": "cli",
        "User-Agent": "claude-cli/2.1.165 (external, local-agent, agent-sdk/0.3.165)",
        "x-client-request-id": str(uuid.uuid4()),
    }
    if effective_betas:
        headers["anthropic-beta"] = ", ".join(effective_betas)
    return headers


def parse_gemini_cli_credentials(api_key_raw: str) -> dict[str, Any]:
    """Parse an Antigravity/Gemini-CLI OAuth credential blob.

    Accepts the Gemini CLI ``oauth_creds.json`` shape (``access_token``,
    ``refresh_token``, ``expiry_date``) and the short ``{token, projectId}``
    form. ``project_id`` is OPTIONAL — when absent it is resolved at request
    time via ``loadCodeAssist`` (the managed ``cloudaicompanionProject``); a
    supplied ``project_id`` is used as-is (override). An ``access_token`` OR a
    ``refresh_token`` is required.
    """
    try:
        parsed = json.loads(api_key_raw)
    except json.JSONDecodeError as exc:
        raise OAuthTransportError("invalid antigravity credentials JSON") from exc
    if not isinstance(parsed, dict):
        raise OAuthTransportError("antigravity credentials must be a JSON object")
    token = parsed.get("access_token") or parsed.get("token") or parsed.get("accessToken")
    project_id = parsed.get("projectId") or parsed.get("project_id")
    refresh_token = (
        parsed.get("refresh_token") or parsed.get("refreshToken") or parsed.get("refresh")
    )
    if not token and not refresh_token:
        raise OAuthTransportError(
            "antigravity credentials need an access_token or a refresh_token"
        )
    expires_at = (
        parsed.get("expires_at")
        or parsed.get("expiry_date")
        or parsed.get("expiresAt")
        or parsed.get("expires")
    )
    return {
        "accessToken": str(token) if token else None,
        "projectId": str(project_id) if project_id else None,
        "refreshToken": str(refresh_token) if refresh_token else None,
        "clientId": parsed.get("client_id") or parsed.get("clientId"),
        "clientSecret": parsed.get("client_secret") or parsed.get("clientSecret"),
        "expiresAt": expires_at,
        "email": parsed.get("email"),
    }


def _openai_messages_to_gemini_contents(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert OpenAI-format messages to Gemini GenerateContent ``contents``.

    OpenAI ``{role, content}`` -> Gemini ``{role, parts: [{text: ...}]}``;
    ``assistant`` maps to Gemini's ``model`` role. Multimodal content lists are
    reduced to their text parts (image input is out of scope for this transport).
    """
    contents: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        gemini_role = "model" if role == "assistant" else (role or "user")
        parts: list[dict[str, Any]] = []
        content = msg.get("content")
        if isinstance(content, str):
            parts.append({"text": content})
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append({"text": part.get("text", "")})
        if not parts:
            parts.append({"text": ""})
        contents.append({"role": gemini_role, "parts": parts})
    return contents


def build_antigravity_request(
    *,
    model: str,
    project_id: str,
    messages: list[dict[str, Any]],
    system_instruction: str | None = None,
    max_output_tokens: int | None = None,
) -> dict[str, Any]:
    request: dict[str, Any] = {
        "project": project_id,
        "model": model,
        "request": {
            "contents": _openai_messages_to_gemini_contents(messages),
        },
    }
    if system_instruction:
        request["request"]["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    generation_config: dict[str, Any] = {}
    if max_output_tokens is not None:
        generation_config["maxOutputTokens"] = max_output_tokens
    if generation_config:
        request["request"]["generationConfig"] = generation_config
    return request


def build_antigravity_headers(access_token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }


# ---------------------------------------------------------------------------
# Access-token refresh (Google OAuth) for the Antigravity transport
# ---------------------------------------------------------------------------

_GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
# Refresh a little before real expiry to avoid edge races.
_REFRESH_SKEW_SECONDS = 60.0
# Process-wide cache keyed by refresh_token -> (access_token, expires_at_epoch_s).
# A single openfusion process refreshes at most once per ~hour per credential.
_ANTIGRAVITY_TOKEN_CACHE: dict[str, tuple[str, float]] = {}


def _expires_at_seconds(value: Any) -> float | None:
    """Normalize an expiry value to epoch seconds (Google uses epoch milliseconds)."""
    if value is None:
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val / 1000.0 if val > 1e12 else val


async def _refresh_google_access_token(
    client: httpx.AsyncClient,
    client_id: str,
    client_secret: str,
    refresh_token: str,
) -> tuple[str, float]:
    """Exchange a refresh_token for a fresh access_token. Returns (token, exp_epoch_s)."""
    try:
        resp = await client.post(
            _GOOGLE_TOKEN_URL,
            data={
                "client_id": client_id,
                "client_secret": client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
    except httpx.HTTPError as exc:
        raise OAuthTransportError(
            f"Google token refresh request failed: {exc}"
        ) from exc
    if resp.status_code != 200:
        raise OAuthTransportError(
            f"Google access-token refresh failed (HTTP {resp.status_code}): "
            f"{resp.text[:200]}"
        )
    try:
        body = resp.json()
    except ValueError as exc:  # json.JSONDecodeError is a ValueError subclass
        raise OAuthTransportError(
            f"Google token refresh returned non-JSON response: {resp.text[:200]}"
        ) from exc
    access_token = body.get("access_token")
    expires_in = body.get("expires_in")
    if not access_token or expires_in is None:
        raise OAuthTransportError(f"Google token refresh returned no access_token: {body}")
    return str(access_token), time.time() + float(expires_in)


_ANTIGRAVITY_PROJECT_CACHE: dict[str, str] = {}


async def _resolve_managed_project(
    client: httpx.AsyncClient,
    access_token: str,
    base_url: str,
    cache_key: str,
) -> str:
    """Resolve the managed Code Assist project via ``loadCodeAssist`` (cached).

    The Antigravity/Code-Assist backend requires ``streamGenerateContent``'s
    ``project`` field to be the *managed* ``cloudaicompanionProject`` returned
    here — NOT one of the user's own GCP projects (those 403). The host is
    derived from ``base_url`` so it stays consistent with the stream endpoint
    (e.g. ``daily-cloudcode-pa`` vs prod).
    """
    key = f"{base_url.rstrip('/')!s}|{cache_key}"
    cached = _ANTIGRAVITY_PROJECT_CACHE.get(key)
    if cached:
        return cached
    url = f"{base_url.rstrip('/')}/v1internal:loadCodeAssist"
    try:
        resp = await client.post(
            url, json={}, headers={"Authorization": f"Bearer {access_token}"}
        )
    except httpx.HTTPError as exc:
        raise OAuthTransportError(f"loadCodeAssist request failed: {exc}") from exc
    if resp.status_code != 200:
        raise OAuthTransportError(
            f"loadCodeAssist failed (HTTP {resp.status_code}): {resp.text[:200]}"
        )
    try:
        body = resp.json()
    except ValueError as exc:  # json.JSONDecodeError
        raise OAuthTransportError(
            f"loadCodeAssist returned non-JSON: {resp.text[:200]}"
        ) from exc
    project = body.get("cloudaicompanionProject")
    if not project:
        raise OAuthTransportError(
            "loadCodeAssist returned no cloudaicompanionProject; set project_id "
            "explicitly in the credential blob"
        )
    _ANTIGRAVITY_PROJECT_CACHE[key] = project
    return project


async def resolve_antigravity_credentials(
    creds: dict[str, Any], client: httpx.AsyncClient, base_url: str
) -> tuple[str, str]:
    """Return a non-expired ``(access_token, project_id)``, refreshing when needed.

    Token refresh is cached process-wide keyed by ``refresh_token``; a legacy
    ``{token, projectId}`` blob with no refresh credentials is used as-is. The
    project is the explicit ``projectId`` override if present, otherwise the
    managed project resolved via ``loadCodeAssist`` (cached).
    """
    project_override = creds.get("projectId")
    access_token = creds.get("accessToken")
    expires_at = _expires_at_seconds(creds.get("expiresAt"))
    refresh_token = creds.get("refreshToken")
    client_id = creds.get("clientId")
    client_secret = creds.get("clientSecret")
    has_refresh = bool(refresh_token and client_id and client_secret)
    now = time.time()

    still_valid = expires_at is not None and expires_at - now > _REFRESH_SKEW_SECONDS
    if access_token and still_valid:
        token = access_token
    elif access_token and expires_at is None and not has_refresh:
        token = access_token  # legacy non-refreshing form
    elif not has_refresh:
        raise OAuthTransportError(
            "antigravity access token is missing or expired and the credential "
            "blob has no client_id/client_secret/refresh_token to refresh it"
        )
    else:
        cached = _ANTIGRAVITY_TOKEN_CACHE.get(refresh_token)
        if cached and cached[1] - now > _REFRESH_SKEW_SECONDS:
            token = cached[0]
        else:
            token, new_exp = await _refresh_google_access_token(
                client, client_id, client_secret, refresh_token
            )
            _ANTIGRAVITY_TOKEN_CACHE[refresh_token] = (token, new_exp)

    if project_override:
        return token, project_override
    project_id = await _resolve_managed_project(
        client, token, base_url, refresh_token or token
    )
    return token, project_id

# ---------------------------------------------------------------------------
# omp credential refresh (bounded subprocess call)
# ---------------------------------------------------------------------------


_OMP_LOGGER = logging.getLogger("openfusion.omp_credentials")
# Refresh a little before real expiry to avoid edge races.
_OMP_REFRESH_SKEW_SECONDS = 60.0
# Timeout for the `omp token <provider>` subprocess call.
_OMP_SUBPROCESS_TIMEOUT_SECONDS = 15.0
# Conservative fixed cache window for opaque (non-JWT) credentials, e.g.
# Anthropic's sk-ant-oat... tokens carry no readable expiry claim. Chosen
# short enough to stay safe even if the true token lifetime is much shorter
# than typical OAuth access tokens (Kimi's JWT, the one credential in this
# codebase with a *readable* expiry, was observed living ~15 minutes).
_OMP_OPAQUE_TOKEN_TTL_SECONDS = 900.0
# Process-wide cache keyed by omp_provider -> (token, expires_at_epoch_s).
_OMP_CREDENTIAL_CACHE: dict[str, tuple[str, float]] = {}


def _decode_jwt_exp(token: str) -> float | None:
    """Decode the ``exp`` claim from a JWT payload (no signature verification).

    Returns the expiry as epoch seconds, or *None* if the token is not a
    well-formed JWT (not 3 dot-separated segments, or the payload is not
    decodable/parseable, or has no ``exp`` claim).
    """
    parts = token.split(".")
    if len(parts) != 3:
        return None
    payload_b64 = parts[1]
    # Pad for base64 decoding.
    padding = 4 - len(payload_b64) % 4
    if padding != 4:
        payload_b64 += "=" * padding
    try:
        payload_bytes = base64.urlsafe_b64decode(payload_b64)
        payload = json.loads(payload_bytes)
    except (ValueError, json.JSONDecodeError):
        return None
    exp = payload.get("exp")
    if exp is None:
        return None
    try:
        return float(exp)
    except (TypeError, ValueError):
        return None


async def _fetch_omp_token(omp_provider: str) -> str:
    """Run ``omp token <omp_provider>`` and return stdout (the credential).

    Raises ``RuntimeError`` on timeout, non-zero exit, or empty output.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            "omp", "token", omp_provider,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=_OMP_SUBPROCESS_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError as exc:
        raise RuntimeError(
            f"omp token {omp_provider} timed out after {_OMP_SUBPROCESS_TIMEOUT_SECONDS}s"
        ) from exc
    except FileNotFoundError as exc:
        raise RuntimeError("omp binary not found on PATH") from exc
    if proc.returncode != 0:
        err_msg = stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"omp token {omp_provider} exited with code {proc.returncode}: {err_msg}"
        )
    token = stdout.decode("utf-8").strip()
    if not token:
        raise RuntimeError(f"omp token {omp_provider} returned empty output")
    return token


async def resolve_omp_credentials(
    omp_provider: str, static_api_key: str
) -> str:
    """Return a valid credential for *omp_provider*, using cache + subprocess refresh.

    Cache key: the ``omp_provider`` string itself (stable, unique per provider).
    JWT-expiry-based staleness detection with skew-aware refresh.
    Falls back to *static_api_key* on any failure (logged as a warning).
    """
    now = time.time()
    cached = _OMP_CREDENTIAL_CACHE.get(omp_provider)
    if cached is not None:
        token, expires_at = cached
        if now < expires_at - _OMP_REFRESH_SKEW_SECONDS:
            return token
    # Cache miss or stale — fetch fresh.
    try:
        fresh_token = await _fetch_omp_token(omp_provider)
    except RuntimeError as exc:
        _OMP_LOGGER.warning(
            "omp token fetch failed for %s, falling back to static api_key: %s",
            omp_provider, exc,
        )
        return static_api_key
    # Decode JWT expiry for caching. Opaque (non-JWT) tokens like Anthropic's
    # sk-ant-oat... have no embedded claim to read, but caching them for a
    # short, conservative fixed window still avoids spawning an omp subprocess
    # on every single dispatch call — the alternative (skip caching entirely)
    # meant every Claude request paid ~1-4s of subprocess latency forever.
    exp_epoch = _decode_jwt_exp(fresh_token)
    if exp_epoch is None:
        exp_epoch = now + _OMP_OPAQUE_TOKEN_TTL_SECONDS
    _OMP_CREDENTIAL_CACHE[omp_provider] = (fresh_token, exp_epoch)
    return fresh_token

# ---------------------------------------------------------------------------
# Response normalization: Anthropic / Antigravity → OpenAI-compatible shape
# ---------------------------------------------------------------------------

_ANTHROPIC_STOP_MAP = {
    "end_turn": "stop",
    "max_tokens": "length",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
}

_ANTIGRAVITY_STOP_MAP = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
}


def merge_antigravity_sse_chunks(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge raw Antigravity SSE data chunks into one non-streaming CCA response.

    Each SSE chunk carries partial ``response.candidates[0].content.parts[].text``;
    the terminal chunk carries ``finishReason`` and ``usageMetadata``. Text parts are
    concatenated and the final finish reason + usage are preserved so the result feeds
    straight into ``normalize_antigravity_response``. Aggregating RAW chunks (not the
    stream-normalizer output) keeps the terminal finish reason/usage that the stream
    normalizer drops.
    """
    text_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    errors: list[Any] = []
    for chunk in chunks:
        response = chunk.get("response") if isinstance(chunk, dict) else None
        if not isinstance(response, dict):
            # Antigravity returns error JSON as bare chunks (no "response" wrapper)
            # when quota is exhausted mid-stream or upstream returns 429 as SSE body.
            # Capture the error so we can raise below instead of silently producing
            # an empty response that the panel would otherwise log as "L1 ok len=0".
            if isinstance(chunk, dict) and chunk.get("error"):
                errors.append(chunk["error"])
            continue
        for cand in response.get("candidates") or []:
            if not isinstance(cand, dict):
                continue
            content = cand.get("content")
            if isinstance(content, dict):
                for part in content.get("parts") or []:
                    if isinstance(part, dict) and "text" in part:
                        text_parts.append(str(part.get("text", "")))
            if cand.get("finishReason"):
                finish_reason = cand.get("finishReason")
        meta = response.get("usageMetadata")
        if isinstance(meta, dict):
            usage = meta
    # If every chunk was an error and no visible text was produced, raise rather than
    # letting the caller treat an empty response as a successful panel member.
    if errors and not text_parts:
        err0 = errors[0] if errors else {}
        msg = err0.get("message", "antigravity returned an error payload") if isinstance(err0, dict) else str(err0)
        code = err0.get("code") if isinstance(err0, dict) else None
        raise UpstreamError(
            f"antigravity returned an error response: {msg}",
            status_code=int(code) if isinstance(code, (int, float)) else None,
        )
    candidate: dict[str, Any] = {"content": {"parts": [{"text": "".join(text_parts)}]}}
    if finish_reason:
        candidate["finishReason"] = finish_reason
    merged: dict[str, Any] = {"candidates": [candidate]}
    if usage:
        merged["usageMetadata"] = usage
    return {"response": merged}


def normalize_anthropic_response(raw: dict[str, Any]) -> dict[str, Any]:
    """Convert a non-streaming Anthropic Messages API response to OpenAI format."""
    blocks = raw.get("content") or []
    text = "".join(
        b.get("text", "")
        for b in blocks
        if isinstance(b, dict) and b.get("type") == "text"
    )
    usage = raw.get("usage") or {}
    prompt = usage.get("input_tokens", 0)
    completion = usage.get("output_tokens", 0)
    finish = _ANTHROPIC_STOP_MAP.get(raw.get("stop_reason", ""), "stop")
    return {
        "id": raw.get("id", ""),
        "object": "chat.completion",
        "model": raw.get("model", ""),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish,
            }
        ],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
    }


def normalize_anthropic_stream_chunk(
    event: dict[str, Any], model: str
) -> dict[str, Any] | None:
    """Convert one Anthropic SSE event to an OpenAI chunk, or *None* to skip."""
    et = event.get("type", "")
    if et == "content_block_delta":
        text = (event.get("delta") or {}).get("text", "")
        if text:
            return {
                "choices": [
                    {"index": 0, "delta": {"content": text}, "finish_reason": None}
                ],
                "model": model,
            }
    elif et == "message_delta":
        usage = event.get("usage") or {}
        out = usage.get("output_tokens", 0)
        finish = _ANTHROPIC_STOP_MAP.get(
            (event.get("delta") or {}).get("stop_reason", ""), "stop"
        )
        return {
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
            "usage": {"completion_tokens": out} if out else None,
            "model": model,
        }
    elif et == "message_start":
        usage = (event.get("message") or {}).get("usage") or {}
        inp = usage.get("input_tokens", 0)
        if inp:
            return {
                "choices": [
                    {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                ],
                "usage": {"prompt_tokens": inp},
                "model": model,
            }
    return None


def normalize_antigravity_response(
    raw: dict[str, Any], model: str
) -> dict[str, Any]:
    """Convert a non-streaming Antigravity CCA response to OpenAI format."""
    resp = raw.get("response", raw)
    candidates = resp.get("candidates") or []
    text = ""
    finish = "stop"
    if candidates:
        c = candidates[0]
        parts = (c.get("content") or {}).get("parts") or []
        text = "".join(
            p.get("text", "") for p in parts if isinstance(p, dict)
        )
        finish = _ANTIGRAVITY_STOP_MAP.get(c.get("finishReason", ""), "stop")
    meta = resp.get("usageMetadata") or {}
    prompt = meta.get("promptTokenCount", 0)
    completion = meta.get("candidatesTokenCount", 0)
    return {
        "id": resp.get("responseId", ""),
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish,
            }
        ],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
    }


def normalize_antigravity_stream_chunk(
    chunk: dict[str, Any], model: str
) -> dict[str, Any] | None:
    """Convert one Antigravity SSE data chunk to an OpenAI chunk, or *None*.

    The terminal chunk often has empty ``text`` but carries ``finishReason`` and
    ``usageMetadata``; it is emitted so streaming clients receive finish/usage
    rather than having them dropped.
    """
    resp = chunk.get("response", chunk)
    candidates = resp.get("candidates") or []
    text = ""
    finish = None
    if candidates:
        c = candidates[0]
        parts = (c.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        if c.get("finishReason"):
            finish = _ANTIGRAVITY_STOP_MAP.get(c["finishReason"], "stop")
    meta = resp.get("usageMetadata")
    usage = None
    if meta:
        usage = {
            "prompt_tokens": meta.get("promptTokenCount", 0),
            "completion_tokens": meta.get("candidatesTokenCount", 0),
            "total_tokens": meta.get("totalTokenCount", 0),
        }
    # Skip only truly-empty chunks (e.g. keepalives) — keep terminal finish/usage.
    if not text and finish is None and usage is None:
        return None
    delta: dict[str, Any] = {}
    if text:
        delta["content"] = text
    result: dict[str, Any] = {
        "choices": [
            {"index": 0, "delta": delta, "finish_reason": finish}
        ],
        "model": model,
    }
    if usage:
        result["usage"] = usage
    return result


def extract_system_from_openai(
    messages: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Split system messages out of an OpenAI-format messages array."""
    system_parts: list[str] = []
    chat_messages: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "system":
            content = msg.get("content", "")
            if isinstance(content, str):
                system_parts.append(content)
        else:
            chat_messages.append(msg)
    system = "\n\n".join(system_parts) if system_parts else None
    return system, chat_messages


def normalize_codex_stream_chunk(
    chunk: dict[str, Any], model: str
) -> dict[str, Any] | None:
    """Convert one Codex SSE event chunk to an OpenAI chunk, or *None*."""
    event_type = str(chunk.get("type") or "").strip()
    text = ""
    finish = None

    if event_type in {"response.output_text.delta", "response.refusal.delta"}:
        text = str(chunk.get("delta") or chunk.get("text") or "")
        if chunk.get("finish_reason"):
            finish = str(chunk.get("finish_reason"))
    elif event_type in {"response.completed", "response.done", "response.incomplete"}:
        finish = "stop"

    usage = chunk.get("usage")
    if not text and finish is None and not usage:
        return None

    delta: dict[str, Any] = {}
    if text:
        delta["content"] = text

    result: dict[str, Any] = {
        "choices": [
            {"index": 0, "delta": delta, "finish_reason": finish}
        ],
        "model": model,
    }
    if isinstance(usage, dict):
        parsed_usage = {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            val = usage.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                parsed_usage[key] = int(val)
        cost = usage.get("cost")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            parsed_usage["cost"] = float(cost)
        if parsed_usage:
            result["usage"] = parsed_usage

    return result


def normalize_codex_response(
    chunks: list[dict[str, Any]], model: str
) -> dict[str, Any]:
    """Merge and normalize Codex SSE chunks into one non-streaming response."""
    text_parts = []
    finish_reason = "stop"
    usage = None

    for chunk in chunks:
        event_type = str(chunk.get("type") or "").strip()
        if event_type in {"response.output_text.delta", "response.refusal.delta"}:
            delta = str(chunk.get("delta") or chunk.get("text") or "")
            if delta:
                text_parts.append(delta)
            if chunk.get("finish_reason"):
                finish_reason = str(chunk.get("finish_reason"))
        elif event_type in {"response.completed", "response.done", "response.incomplete"}:
            finish_reason = "stop"

        chunk_usage = chunk.get("usage")
        if isinstance(chunk_usage, dict):
            usage = chunk_usage

    content = "".join(text_parts)
    result: dict[str, Any] = {
        "id": "",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage:
        parsed_usage = {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            val = usage.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                parsed_usage[key] = int(val)
        cost = usage.get("cost")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            parsed_usage["cost"] = float(cost)
        if parsed_usage:
            result["usage"] = parsed_usage
    return result


# ---------------------------------------------------------------------------
# OpenAI Responses API helpers (for providers like Sakana that use /v1/responses)
# ---------------------------------------------------------------------------


def build_responses_api_headers(api_key: str) -> dict[str, str]:
    """Plain Bearer auth headers for OpenAI Responses API endpoints."""
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

# ---------------------------------------------------------------------------
# CommandCode credential parsing
# ---------------------------------------------------------------------------

_COMMANDCODE_CREDENTIAL_RECORD_KEYS = ("command-code", "commandcode")


def _extract_commandcode_key(record: dict[str, Any]) -> str | None:
    """Extract a bearer token from a CommandCode credential record.

    Port of ``converters.ts:apiKeyFromCredentialRecord`` (lines 49-57).
    Handles both the CC CLI format (``{"type":"api","key":"..."}``) and the
    pi-agent OAuth format (``{"type":"oauth","access":"..."}``).
    Falls back to ``key`` or ``access`` when ``type`` is absent.
    """
    cred_type = record.get("type")
    if cred_type == "api":
        return record.get("key") if isinstance(record.get("key"), str) else None
    if cred_type == "oauth":
        return record.get("access") if isinstance(record.get("access"), str) else None
    # No explicit type — try both.
    for field in ("key", "access"):
        value = record.get(field)
        if isinstance(value, str):
            return value
    return None


def parse_commandcode_credentials(api_key_raw: str) -> str:
    """Extract a bearer token from a CommandCode credential blob.

    Mirrors ``parse_gemini_cli_credentials``: the ``api_key`` config field holds
    a JSON string (typically via ``${COMMANDCODE_CREDENTIALS}`` env var) containing
    the credential file contents.

    Port of ``converters.ts:getApiKey`` (lines 59-96), file-reading branch only.
    Supports the same credential formats the CC CLI and pi-agent write:

    - ``{"apiKey": "user_..."}`` — direct ``apiKey`` field (CC CLI default)
    - ``{"commandcode": {"type":"oauth","access":"..."}}`` — pi-agent OAuth store
    - ``{"command-code": {"type":"api","key":"..."}}`` — CC CLI credential record
    - ``{"commandcode": "raw-token"}``` — legacy string field

    Raises ``OAuthTransportError`` if no usable token is found.
    """
    try:
        creds = json.loads(api_key_raw)
    except (json.JSONDecodeError, ValueError) as exc:
        raise OAuthTransportError(
            "invalid commandcode credentials: not valid JSON - the "
            "${COMMANDCODE_CREDENTIALS} value must be a single JSON object "
            '(e.g. {"apiKey": "..."}); check for stray characters appended '
            "after the closing brace"
        ) from exc

    if not isinstance(creds, dict):
        raise OAuthTransportError(
            "invalid commandcode credentials: expected JSON object"
        )

    # Direct apiKey field — the CC CLI default format.
    direct_key = creds.get("apiKey")
    if isinstance(direct_key, str) and direct_key:
        return direct_key

    # Legacy: plain string field.
    legacy = creds.get("commandcode")
    if isinstance(legacy, str) and legacy:
        return legacy

    # Nested credential records (pi-agent OAuth store / CC CLI credential record).
    for record_key in _COMMANDCODE_CREDENTIAL_RECORD_KEYS:
        record = creds.get(record_key)
        if isinstance(record, dict):
            token = _extract_commandcode_key(record)
            if token:
                return token

    raise OAuthTransportError(
        "invalid commandcode credentials: no apiKey, commandcode, or "
        "command-code field found"
    )

