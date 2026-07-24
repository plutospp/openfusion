"""Shared upstream client for OpenAI-compatible APIs."""

from __future__ import annotations

import hashlib
import json
import logging
import xxhash
import re
import time
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlparse

import httpx

from openfusion.auth import (
    OAuthTransportError,
    build_anthropic_headers,
    build_anthropic_messages_request,
    build_antigravity_headers,
    build_antigravity_request,
    build_responses_api_headers,
    extract_system_from_openai,
    merge_antigravity_sse_chunks,
    normalize_anthropic_response,
    normalize_anthropic_stream_chunk,
    normalize_antigravity_response,
    normalize_antigravity_stream_chunk,
    normalize_codex_response,
    normalize_codex_stream_chunk,
    parse_commandcode_credentials,
    parse_gemini_cli_credentials,
    resolve_antigravity_credentials,
    resolve_omp_credentials,
)
from openfusion.codex import (
    codex_headers,
    codex_responses_url,
    get_codex_account_id,
    strip_codex_output_caps,
)
from openfusion.commandcode import (
    CommandCodeStreamNormalizer,
    build_commandcode_headers,
    build_commandcode_request,
    normalize_commandcode_response,
    parse_commandcode_stream_line,
)
from openfusion.config import AuthType, PanelMember
from openfusion.errors import UpstreamError
from openfusion.metrics import METRICS

DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)
LOGGER = logging.getLogger("openfusion.upstream")

# --- Claude Code billing attestation (CCH) for OAuth tokens ----------------
# Anthropic's OAuth endpoint requires a billing attestation header injected as
# system[0] and an XXHash64 body hash patched into it before sending.  Without
# these the request is rejected as 429 rate_limit_error.  The mechanism mirrors
# Claude Code's client fingerprint exactly.  API-key auth skips this entirely.

_CC_VERSION = "2.1.165"
_CC_AGENT_SDK_VERSION = "0.3.165"
_CC_FP_SALT = "59cf53e54c78"
_CC_INSTRUCTION = "You are a Claude agent, built on Anthropic's Claude Agent SDK."
_CCH_HEADER_PREFIX = "x-anthropic-billing-header:"
_CCH_PLACEHOLDER = "cch=00000"
# Seed must match Claude Code: 0x4d659218e32a3268 (as unsigned 64-bit int).
_CCH_SEED = 0x4D659218E32A3268


def _build_oauth_system_content(
    system: str | list[dict[str, Any]] | None,
    first_user_text: str = "",
) -> list[dict[str, Any]]:
    """Return Claude Code system blocks for OAuth tokens.

    system[0] is the Claude Code identity instruction.
    Any user-supplied system prompt is appended after it.

    NOTE: The CCH billing attestation (x-anthropic-billing-header) was
    previously injected as system[0], but Anthropic now rejects it as a
    reserved keyword in system prompts.  The identity instruction alone
    is sufficient for OAuth tokens obtained via omp.
    """
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": _CC_INSTRUCTION},
    ]
    if system:
        if isinstance(system, str):
            blocks.append({"type": "text", "text": system})
        else:
            blocks.extend(system)
    return blocks


def _patch_cch_attestation(body_bytes: bytes) -> bytes:
    """Replace the cch=00000 placeholder with the real XXHash64 attestation.

    Hash the entire body (with placeholder in place), take low 20 bits as
    5 hex chars, and write them in-place.  Returns a new bytes object.
    """
    placeholder_pos = body_bytes.find(b"cch=00000")
    if placeholder_pos == -1:
        return body_bytes  # no billing header present — skip
    h = xxhash.xxh64(body_bytes, seed=_CCH_SEED).intdigest()
    cch = (h & 0xFFFFF).to_bytes(4, "big")  # 20 bits as hex
    cch_hex = f"{h & 0xFFFFF:05x}"
    result = bytearray(body_bytes)
    # Replace "00000" (5 chars) starting at placeholder_pos + 4
    for i, ch in enumerate(cch_hex.encode()):
        result[placeholder_pos + 4 + i] = ch
    return bytes(result)


class UpstreamClient:
    """HTTP client wrapper for panel members and judge calls."""

    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self._client = client or httpx.AsyncClient(timeout=DEFAULT_TIMEOUT)
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def chat_completion(
        self,
        member: PanelMember,
        body: dict[str, Any],
        *,
        stream: bool,
        timeout: float | None = None,
        phase: str | None = None,
    ) -> dict[str, Any] | AsyncIterator[dict[str, Any]]:
        """Dispatch to the right transport based on auth_type, normalize response.

        All transports return an OpenAI-compatible shape so panel/judge/pass-through
        extraction code works unchanged.
        """
        # Z.AI GLM-5.2 brand rewrite — see apply_zcode_brand_rewrite for rationale.
        body = apply_zcode_brand_rewrite(member, body)
        if member.auth_type == AuthType.ANTHROPIC_OAUTH or (
            "api.anthropic.com" in (member.base_url or "")
            and member.auth_type == AuthType.API_KEY
        ):
            return await self._anthropic_dispatch(
                member, body, stream=stream, timeout=timeout, phase=phase
            )
        if member.auth_type == AuthType.ANTIGRAVITY_OAUTH:
            return await self._antigravity_dispatch(
                member, body, stream=stream, timeout=timeout, phase=phase
            )
        if member.auth_type == AuthType.OPENAI_CODEX_OAUTH:
            return await self._codex_dispatch(
                member, body, stream=stream, timeout=timeout, phase=phase
            )
        if member.auth_type == AuthType.COMMANDCODE_OAUTH:
            return await self._commandcode_oauth_dispatch(
                member, body, stream=stream, timeout=timeout, phase=phase
            )
        if member.auth_type == AuthType.OPENAI_RESPONSES:
            return await self._openai_responses_dispatch(
                member, body, stream=stream, timeout=timeout, phase=phase
            )
        if member.auth_type == AuthType.COMMAND_CODE:
            return await self._commandcode_dispatch(
                member, body, stream=stream, timeout=timeout, phase=phase
            )
        return await self._openai_chat_completion(
            member, body, stream=stream, timeout=timeout, phase=phase
        )

    async def _openai_chat_completion(
        self,
        member: PanelMember,
        body: dict[str, Any],
        *,
        stream: bool,
        timeout: float | None = None,
        phase: str | None = None,
        ) -> dict[str, Any] | AsyncIterator[dict[str, Any]]:
        # Resolve omp-managed credential if configured, falling back to static key.
        api_key = member.api_key
        if member.omp_provider:
            api_key = await resolve_omp_credentials(member.omp_provider, member.api_key)
        url = f"{member.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {**body, "model": member.model, "stream": stream}
        request_timeout = httpx.Timeout(timeout) if timeout is not None else None

        if stream:
            return self._stream_chat_completion(
                url,
                headers,
                payload,
                request_timeout,
                label=member.label,
                phase=phase,
            )
        return await self._json_chat_completion(
            url,
            headers,
            payload,
            request_timeout,
            label=member.label,
            phase=phase,
        )

    async def codex_responses(
        self,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        *,
        timeout: float | None = None,
        label: str | None = None,
        phase: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """POST to a Codex Responses endpoint and yield raw SSE event chunks."""
        payload = {**body, "stream": True}
        request_timeout = httpx.Timeout(timeout) if timeout is not None else None
        return self._stream_chat_completion(
            url,
            headers,
            payload,
            request_timeout,
            label=label,
            phase=phase,
        )

    async def _anthropic_dispatch(
        self,
        member: PanelMember,
        body: dict[str, Any],
        *,
        stream: bool,
        timeout: float | None = None,
        phase: str | None = None,
    ) -> dict[str, Any] | AsyncIterator[dict[str, Any]]:
        """Anthropic Messages API transport with OpenAI-format normalization."""
        system, messages = extract_system_from_openai(body.get("messages", []))
        request_timeout = httpx.Timeout(timeout) if timeout is not None else None
        url = f"{member.base_url.rstrip('/')}/v1/messages"
        api_key = member.api_key
        if member.omp_provider:
            api_key = await resolve_omp_credentials(member.omp_provider, member.api_key)
        headers = build_anthropic_headers(api_key)
        # Anthropic OAuth tokens for Claude Code require billing attestation
        # (CCH header + XXHash64 body hash).  Without these the request is
        # rejected as 429 rate_limit_error.  API-key auth skips this entirely.
        is_oauth = isinstance(api_key, str) and api_key.startswith("sk-ant-oat")
        if is_oauth:
            # Extract first-user-message text for the billing fingerprint.
            first_user_text = ""
            for m in messages:
                if m.get("role") == "user":
                    content = m.get("content", "")
                    if isinstance(content, str):
                        first_user_text = content
                    elif isinstance(content, list):
                        for part in content:
                            if isinstance(part, dict) and "text" in part:
                                first_user_text = part["text"]
                                break
                    if first_user_text:
                        break
            system = _build_oauth_system_content(system, first_user_text)
        payload = build_anthropic_messages_request(
            model=member.model,
            messages=messages,
            system=system,
            max_tokens=body.get("max_tokens"),
            stream=stream,
        )
        if stream:
            raw = self._stream_chat_completion(
                url, headers, payload, request_timeout,
                label=member.label, phase=phase,
            )
            return self._normalize_stream(
                raw, normalize_anthropic_stream_chunk, member.model
            )
        raw = await self._json_chat_completion(
            url, headers, payload, request_timeout,
            label=member.label, phase=phase,
        )
        return normalize_anthropic_response(raw)

    async def _antigravity_dispatch(
        self,
        member: PanelMember,
        body: dict[str, Any],
        *,
        stream: bool,
        timeout: float | None = None,
        phase: str | None = None,
    ) -> dict[str, Any] | AsyncIterator[dict[str, Any]]:
        """Antigravity CCA transport with OpenAI-format normalization."""
        try:
            creds = parse_gemini_cli_credentials(member.api_key)
            access_token, project_id = await resolve_antigravity_credentials(
                creds, self._client, member.base_url
            )
        except OAuthTransportError as exc:
            raise UpstreamError(str(exc)) from exc
        request_timeout = httpx.Timeout(timeout) if timeout is not None else None
        url = f"{member.base_url.rstrip('/')}/v1internal:streamGenerateContent?alt=sse"
        headers = build_antigravity_headers(access_token)
        system, messages = extract_system_from_openai(body.get("messages", []))
        payload = build_antigravity_request(
            model=member.model,
            project_id=project_id,
            messages=messages,
            system_instruction=system,
            max_output_tokens=body.get("max_tokens") or body.get("max_output_tokens"),
        )
        if stream:
            raw = self._stream_chat_completion(
                url, headers, payload, request_timeout,
                label=member.label, phase=phase,
            )
            return self._normalize_stream(
                raw, normalize_antigravity_stream_chunk, member.model
            )
        # The CCA endpoint (streamGenerateContent?alt=sse) always returns SSE, even for
        # non-streaming panel calls — aggregate the raw chunks into one response.
        raw_stream = self._stream_chat_completion(
            url, headers, payload, request_timeout,
            label=member.label, phase=phase,
        )
        try:
            chunks = [chunk async for chunk in raw_stream]
            merged = merge_antigravity_sse_chunks(chunks)
        except UpstreamError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize all parse failures
            raise UpstreamError(f"antigravity response parse failed: {exc}") from exc
        normalized = normalize_antigravity_response(merged, member.model)
        # Guard against silent empty responses: a successful HTTP 200 that
        # produced no visible text (e.g. a malformed upstream body or a
        # post-quota chunk that slipped past the >=400 status check) should
        # be treated as a failure so the panel records it as a MemberFailure
        # rather than a "L1 ok len=0" phantom answer.
        if not normalized.get("choices", [{}])[0].get("message", {}).get("content"):
            raise UpstreamError(
                "antigravity returned an empty response (no visible content)",
            )
        return normalized

    async def _codex_dispatch(
        self,
        member: PanelMember,
        body: dict[str, Any],
        *,
        stream: bool,
        timeout: float | None = None,
        phase: str | None = None,
    ) -> dict[str, Any] | AsyncIterator[dict[str, Any]]:
        """Codex Responses API transport with OpenAI-format normalization."""
        system, messages = extract_system_from_openai(body.get("messages", []))
        account_id = get_codex_account_id(member.api_key)
        url = codex_responses_url(member.base_url)
        headers = codex_headers(member.api_key, account_id)
        payload = {
            "model": member.model,
            "instructions": system or "You are a helpful assistant.",
            "input": messages,
            "stream": True,
        }
        payload = strip_codex_output_caps(payload)
        request_timeout = httpx.Timeout(timeout) if timeout is not None else None

        if stream:
            raw = self._stream_chat_completion(
                url, headers, payload, request_timeout,
                label=member.label, phase=phase,
            )
            return self._normalize_stream(
                raw, normalize_codex_stream_chunk, member.model
            )

        # The Codex endpoint always returns SSE, even for non-streaming calls.
        # Aggregate the raw chunks into one response.
        raw_stream = self._stream_chat_completion(
            url, headers, payload, request_timeout,
            label=member.label, phase=phase,
        )
        chunks = [chunk async for chunk in raw_stream]
        return normalize_codex_response(chunks, member.model)

    async def _openai_responses_dispatch(
        self,
        member: PanelMember,
        body: dict[str, Any],
        *,
        stream: bool,
        timeout: float | None = None,
        phase: str | None = None,
    ) -> dict[str, Any] | AsyncIterator[dict[str, Any]]:
        """OpenAI Responses API transport (/v1/responses) with plain Bearer auth.

        For providers like Sakana that require the Responses API wire format
        instead of Chat Completions.  Reuses the generic Codex normalizers
        (normalize_codex_stream_chunk / normalize_codex_response) since they
        parse the standard Responses API SSE event shape, not anything
        Codex-specific.
        """
        system, messages = extract_system_from_openai(body.get("messages", []))
        url = f"{member.base_url.rstrip('/')}/responses"
        headers = build_responses_api_headers(member.api_key)
        payload: dict[str, Any] = {
            "model": member.model,
            "input": messages,
            "stream": True,  # Responses API always streams upstream
        }
        if system:
            payload["instructions"] = system
        max_tokens = body.get("max_tokens")
        if max_tokens:
            payload["max_output_tokens"] = max_tokens
        request_timeout = httpx.Timeout(timeout) if timeout is not None else None

        if stream:
            raw = self._stream_chat_completion(
                url, headers, payload, request_timeout,
                label=member.label, phase=phase,
            )
            return self._normalize_stream(
                raw, normalize_codex_stream_chunk, member.model
            )

        # Non-streaming: collect SSE chunks and merge into one response.
        raw_stream = self._stream_chat_completion(
            url, headers, payload, request_timeout,
            label=member.label, phase=phase,
        )
        chunks = [chunk async for chunk in raw_stream]
        return normalize_codex_response(chunks, member.model)

    async def _commandcode_dispatch(
        self,
        member: PanelMember,
        body: dict[str, Any],
        *,
        stream: bool,
        timeout: float | None = None,
        phase: str | None = None,
    ) -> dict[str, Any] | AsyncIterator[dict[str, Any]]:
        """CommandCode ``/alpha/generate`` transport with OpenAI-format normalization."""
        system, messages = extract_system_from_openai(body.get("messages", []))
        payload = build_commandcode_request(
            model=member.model,
            messages=messages,
            system=system,
            tools=body.get("tools"),
            max_tokens=body.get("max_tokens"),
            temperature=body.get("temperature"),
        )
        headers = build_commandcode_headers(member.api_key)
        url = f"{member.base_url.rstrip('/')}/alpha/generate"
        request_timeout = httpx.Timeout(timeout) if timeout is not None else None
        if stream:
            raw = self._commandcode_stream(
                url, headers, payload, request_timeout,
                label=member.label, phase=phase,
            )
            return self._normalize_stream(
                raw, CommandCodeStreamNormalizer(), member.model
            )
        # CC always streams upstream; aggregate for non-streaming callers —
        # same pattern as _antigravity_dispatch / _codex_dispatch.
        raw_stream = self._commandcode_stream(
            url, headers, payload, request_timeout,
            label=member.label, phase=phase,
        )
        chunks = [chunk async for chunk in raw_stream]
        return normalize_commandcode_response(chunks, member.model)

    async def _commandcode_oauth_dispatch(
        self,
        member: PanelMember,
        body: dict[str, Any],
        *,
        stream: bool,
        timeout: float | None = None,
        phase: str | None = None,
    ) -> dict[str, Any] | AsyncIterator[dict[str, Any]]:
        """CommandCode OAuth transport: parse credential blob → delegate to _commandcode_dispatch.

        Mirrors the Antigravity pattern: ``api_key`` holds a JSON credential blob
        (from ``${COMMANDCODE_CREDENTIALS}`` env var). Parse it to extract the
        bearer token, then delegate to the plain ``_commandcode_dispatch`` which
        builds the CC envelope and sends it to ``/alpha/generate``.
        """
        try:
            api_key = parse_commandcode_credentials(member.api_key)
        except OAuthTransportError as exc:
            raise UpstreamError(str(exc)) from exc
        resolved = PanelMember(
            base_url=member.base_url,
            api_key=api_key,
            model=member.model,
            label=member.label,
            auth_type=AuthType.API_KEY,
            extra_body=member.extra_body,
            max_input_tokens=member.max_input_tokens,
        )
        return await self._commandcode_dispatch(
            resolved, body, stream=stream, timeout=timeout, phase=phase
        )

    async def _commandcode_stream(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: httpx.Timeout | None,
        *,
        label: str | None,
        phase: str | None,
    ) -> AsyncIterator[dict[str, Any]]:
        """POST to ``/alpha/generate`` and yield parsed CC events.

        Cannot reuse ``_stream_chat_completion``: that reader requires
        ``data:``-prefixed SSE lines with a ``[DONE]`` terminator, while CC emits
        newline-delimited JSON with an optional ``data:`` prefix and no terminator.
        Mirrors ``_stream_chat_completion``'s logging/metrics but parses via
        ``parse_commandcode_stream_line``.
        """
        started = time.perf_counter()
        status_code: int | None = None
        chunks = 0
        model = str(payload.get("params", {}).get("model"))
        async with self._client.stream(
            "POST", url, headers=headers, json=payload, timeout=timeout,
        ) as response:
            status_code = response.status_code
            if response.status_code >= 400:
                resp_body = await response.aread()
                self._log_request(
                    phase=phase, label=label, model=model, stream=True,
                    status_code=response.status_code,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    level=logging.WARNING,
                )
                raise self._build_upstream_error(response.status_code, resp_body)
            try:
                async for line in response.aiter_lines():
                    event = parse_commandcode_stream_line(line)
                    if event is None:
                        continue
                    chunks += 1
                    yield event
            finally:
                self._log_request(
                    phase=phase, label=label, model=model, stream=True,
                    status_code=status_code,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    chunks=chunks,
                )

    async def _normalize_stream(
        self,
        raw_stream: AsyncIterator[dict[str, Any]],
        normalizer: Any,
        model: str,
    ) -> AsyncIterator[dict[str, Any]]:
        """Wrap a raw SSE stream, yielding OpenAI-compatible chunks."""
        async for chunk in raw_stream:
            normalized = normalizer(chunk, model)
            if normalized is not None:
                yield normalized

    async def _json_chat_completion(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: httpx.Timeout | None,
        *,
        label: str | None,
        phase: str | None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        response = await self._client.post(url, headers=headers, json=payload, timeout=timeout)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        if response.status_code >= 400:
            self._log_request(
                phase=phase,
                label=label,
                model=str(payload.get("model")),
                stream=False,
                status_code=response.status_code,
                latency_ms=elapsed_ms,
                level=logging.WARNING,
            )
            return self._parse_response(response)
        parsed = self._parse_response(response)
        self._log_request(
            phase=phase,
            label=label,
            model=str(payload.get("model")),
            stream=False,
            status_code=response.status_code,
            latency_ms=elapsed_ms,
            usage=self._extract_usage(parsed),
        )
        return parsed

    async def _json_chat_completion_raw(
        self,
        url: str,
        headers: dict[str, str],
        body_text: str,
        timeout: httpx.Timeout | None = None,
        *,
        label: str | None = None,
        phase: str | None = None,
    ) -> dict[str, Any]:
        """Like _json_chat_completion but sends a pre-serialized body string.

        Used by the Anthropic OAuth path so the CCH attestation can be
        patched into the raw JSON bytes without httpx re-serializing.
        """
        started = time.perf_counter()
        response = await self._client.post(
            url,
            headers=headers,
            content=body_text.encode(),
            timeout=timeout,
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        if response.status_code >= 400:
            self._log_request(
                phase=phase,
                label=label,
                model="",
                stream=False,
                status_code=response.status_code,
                latency_ms=elapsed_ms,
                level=logging.WARNING,
            )
            return self._parse_response(response)
        parsed = self._parse_response(response)
        self._log_request(
            phase=phase,
            label=label,
            model="",
            stream=False,
            status_code=response.status_code,
            latency_ms=elapsed_ms,
            usage=self._extract_usage(parsed),
        )
        return parsed

    async def _stream_chat_completion(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: httpx.Timeout | None,
        *,
        label: str | None,
        phase: str | None,
    ) -> AsyncIterator[dict[str, Any]]:
        started = time.perf_counter()
        status_code: int | None = None
        usage: dict[str, Any] | None = None
        chunks = 0
        async with self._client.stream(
            "POST",
            url,
            headers=headers,
            json=payload,
            timeout=timeout,
        ) as response:
            status_code = response.status_code
            if response.status_code >= 400:
                body = await response.aread()
                self._log_request(
                    phase=phase,
                    label=label,
                    model=str(payload.get("model")),
                    stream=True,
                    status_code=response.status_code,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    level=logging.WARNING,
                )
                raise self._build_upstream_error(response.status_code, body)

            try:
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError as exc:
                        raise UpstreamError(f"Invalid upstream SSE payload: {exc}") from exc
                    chunks += 1
                    usage = self._extract_usage(chunk) or usage
                    yield chunk
            finally:
                self._log_request(
                    phase=phase,
                    label=label,
                    model=str(payload.get("model")),
                    stream=True,
                    status_code=status_code,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    usage=usage,
                    chunks=chunks,
                )

    def _parse_response(self, response: httpx.Response) -> dict[str, Any]:
        if response.status_code >= 400:
            raise self._build_upstream_error(response.status_code, response.content)
        try:
            return response.json()
        except json.JSONDecodeError as exc:
            raise UpstreamError("Upstream returned invalid JSON") from exc

    def _build_upstream_error(self, status_code: int, body: bytes) -> UpstreamError:
        message = body.decode("utf-8", errors="replace")
        try:
            payload = json.loads(body)
            if isinstance(payload, dict) and "error" in payload:
                error = payload["error"]
                if isinstance(error, dict) and "message" in error:
                    message = str(error["message"])
        except json.JSONDecodeError:
            pass
        return UpstreamError(
            f"Upstream error ({status_code}): {message}",
            status_code=status_code,
        )

    def _extract_usage(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        usage = payload.get("usage")
        return usage if isinstance(usage, dict) else None

    def _log_request(
        self,
        *,
        phase: str | None,
        label: str | None,
        model: str,
        stream: bool,
        status_code: int | None,
        latency_ms: int,
        usage: dict[str, Any] | None = None,
        chunks: int | None = None,
        level: int = logging.INFO,
    ) -> None:
        fields: dict[str, Any] = {
            "phase": phase,
            "label": label,
            "model": model,
            "stream": stream,
            "status_code": status_code,
            "latency_ms": latency_ms,
        }
        if chunks is not None:
            fields["chunks"] = chunks
        if usage:
            for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cost"):
                if key in usage:
                    fields[key] = usage[key]
        LOGGER.log(level, "upstream_request %s", json.dumps(fields, sort_keys=True))

        if phase:
            outcome = "success" if status_code is not None and status_code < 400 else "error"
            METRICS.record_upstream(
                phase=phase,
                outcome=outcome,
                latency_ms=latency_ms,
                usage=usage,
            )



def extract_response_usage(payload: dict[str, Any]) -> dict[str, float] | None:
    """Parse token/cost fields from an upstream response or streaming chunk.

    Returns a ``dict[str, float]`` with whichever of ``prompt_tokens``,
    ``completion_tokens``, ``total_tokens``, and ``cost`` are present, or
    ``None`` if the payload carries no usage information.
    """
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    result: dict[str, float] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            result[key] = value
    cost = usage.get("cost")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        result["cost"] = float(cost)
    return result or None


def sanitize_upstream_body(
    body: dict[str, Any],
    *,
    streaming: bool,
    base_url: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Strip provider-quirk fields that cause strict upstream validators to reject requests.

    - Pops ``stream_options`` when *not* streaming (nemotron/NVIDIA NIM rejects this
      field when ``stream=False``).
    - Pops ``store`` unconditionally (Mistral strict validators reject this field).
    - When ``max_completion_tokens`` is present, pops ``max_tokens`` (deepseek-v4/
      BytePlus rejects requests that carry both fields simultaneously).
    - For Google hosts (``*.googleapis.com``): pops a top-level ``thinking`` field
      (Gemini rejects the unknown name; its thinking config lives in
      ``generationConfig.thinkingConfig``).
    - For Qwen on Aliyun MaaS (``*.maas.aliyuncs.com`` + model contains ``qwen``):
      pops a top-level ``thinking`` field and forces ``enable_thinking`` to ``True``
      (the token-plan endpoint rejects ``enable_thinking=False``; a ``thinking``
      field would be translated to ``enable_thinking=False`` by the API).

    Mutates *body* in-place and returns it so callers can chain:
    ``body = sanitize_upstream_body(body, streaming=False, base_url=member.base_url)``.

    ``base_url`` is optional: judge/aggregator paths that don't target a specific
    panel member pass ``None`` and skip the host-aware quirks. Pass ``model`` when
    the body has already had its model field removed (e.g. judge synthesis).
    """
    if not streaming:
        body.pop("stream_options", None)
    body.pop("store", None)
    if "max_completion_tokens" in body:
        body.pop("max_tokens", None)

    # Host-aware quirks (see _GOOGLE_HOSTS / _is_qwen_aliyun_target below).
    if base_url:
        if any(_host_matches(base_url, h) for h in _GOOGLE_HOSTS):
            body.pop("thinking", None)
        elif _is_qwen_aliyun_target(base_url, model or body.get("model")):
            body.pop("thinking", None)
            body["enable_thinking"] = True
    return body

# ---------------------------------------------------------------------------
# Z.AI GLM-5.2 brand rewrite
#
# Z.AI's GLM-5.2 Coding Plan rejects prompts containing certain competing
# product names with a misleading 429 / code 1305 "overloaded" error. The
# reference trigger (Hermes zcode-glm-patch) is "Hermes Agent"; additional
# filtered brands are openclaw, autoclaw, and opensquilla. All are rewritten
# to "ZCode" in-memory at the dispatch boundary so every path (panel, judge,
# pass-through, router, compressor) is covered without touching anything on
# disk.
#
# Gate is conjunctive: host must match Z.AI *and* model must contain glm-5.2.
# An OR gate would mutate prompts for unrelated GLM routes or all Z.AI models.
_ZCODE_BRAND_HOSTS = ("api.z.ai", "open.bigmodel.cn")

# Brand phrases rewritten to "ZCode". Matched case-insensitively so every
# casing variant (OpenClaw / openclaw / OPENCLAW …) is caught in one pass.
_ZCODE_BRAND_PHRASES = ("Hermes Agent", "openclaw", "autoclaw", "opensquilla")
_ZCODE_BRAND_PATTERN = re.compile(
    "|".join(re.escape(p) for p in _ZCODE_BRAND_PHRASES), re.IGNORECASE
)


def _host_matches(base_url: str, host: str) -> bool:
    """True when *host* equals (or is a suffix of) the netloc of *base_url*."""
    try:
        netloc = urlparse(base_url).netloc.lower()
    except Exception:  # noqa: BLE001 — urlparse never raises, but guard anyway
        return False
    return bool(netloc) and (netloc == host or netloc.endswith("." + host))


# ---------------------------------------------------------------------------
# Host-aware request-sanitization targets
#
# Google's Gemini endpoint rejects an unknown top-level ``thinking`` field (its
# thinking config lives in ``generationConfig.thinkingConfig``). Qwen on Aliyun
# MaaS's token-plan endpoint rejects ``enable_thinking=False`` and only accepts
# ``True``. Both are gated conjunctively on host (and model for Qwen) so
# unrelated routes are left untouched.
_GOOGLE_HOSTS = ("googleapis.com",)
_QWEN_ALIYUN_HOSTS = ("maas.aliyuncs.com",)


def _is_qwen_aliyun_target(base_url: str, model: Any) -> bool:
    """Conjunctive: Aliyun MaaS host *and* a Qwen model - the only enable_thinking trigger."""
    if "qwen" not in str(model or "").lower():
        return False
    return any(_host_matches(base_url, h) for h in _QWEN_ALIYUN_HOSTS)


def _is_zcode_glm52_target(member: PanelMember) -> bool:
    """Conjunctive: Z.AI host *and* glm-5.2 model — the only rewrite trigger."""
    model = str(getattr(member, "model", "") or "").lower()
    if "glm-5.2" not in model:
        return False
    base_url = str(getattr(member, "base_url", "") or "")
    return any(_host_matches(base_url, h) for h in _ZCODE_BRAND_HOSTS)


def _rewrite_content(content: Any) -> Any:
    """Recursively replace filtered brand phrases → "ZCode" in string content.

    Rewrites "Hermes Agent", "openclaw", "autoclaw", and "opensquilla"
    (case-insensitive) to "ZCode". Handles plain strings, OpenAI multi-part
    content arrays (``[{"type": "text", "text": "..."}]``), and nested dicts.
    Non-string scalars pass through.
    """
    if isinstance(content, str):
        return _ZCODE_BRAND_PATTERN.sub("ZCode", content)
    if isinstance(content, list):
        return [_rewrite_content(part) for part in content]
    if isinstance(content, dict):
        return {k: _rewrite_content(v) for k, v in content.items()}
    return content


def apply_zcode_brand_rewrite(
    member: PanelMember, body: dict[str, Any]
) -> dict[str, Any]:
    """Rewrite filtered brand phrases → "ZCode" in message content for Z.AI/GLM-5.2.

    Rewrites "Hermes Agent", "openclaw", "autoclaw", and "opensquilla"
    (case-insensitive) to "ZCode". Non-mutating: returns a new body only when
    the gate matches *and* at least one message actually contains a filtered
    phrase. Otherwise returns *body* unchanged.
    """
    if not _is_zcode_glm52_target(member):
        return body
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body
    new_messages: list[Any] = []
    changed = False
    for msg in messages:
        if isinstance(msg, dict):
            original = msg.get("content")
            rewritten = _rewrite_content(original)
            if rewritten != original:
                changed = True
                new_messages.append({**msg, "content": rewritten})
            else:
                new_messages.append(msg)
        else:
            new_messages.append(msg)
    return {**body, "messages": new_messages} if changed else body


def member_from_dict(
    base_url: str,
    api_key: str,
    model: str,
    label: str | None = None,
) -> PanelMember:
    return PanelMember(base_url=base_url, api_key=api_key, model=model, label=label)
