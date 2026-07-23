"""Tests for omp credential refresh mechanism (resolve_omp_credentials).

Covers: JWT expiry decode, cache hit (no repeat omp call within skew window),
cache miss/refresh (mocked subprocess), fallback to static api_key on omp
failure, and the regression test proving a member/judge WITHOUT omp_provider
dispatches exactly as before.
"""
from __future__ import annotations

import asyncio
import base64
import json
import time
from unittest.mock import AsyncMock, patch

import pytest
import respx

from openfusion import auth as auth_mod
from openfusion.auth import _decode_jwt_exp, resolve_omp_credentials
from openfusion.config import AuthType, JudgeConfig, PanelMember
from openfusion.upstream import UpstreamClient


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_jwt(exp_epoch: float, payload_extra: dict | None = None) -> str:
    """Build a minimal 3-segment JWT with the given ``exp`` claim."""
    header = base64.urlsafe_b64encode(json.dumps({"alg": "none"}).encode()).rstrip(b"=")
    payload_dict = {"exp": exp_epoch, "client_id": "test"}
    if payload_extra:
        payload_dict.update(payload_extra)
    payload = base64.urlsafe_b64encode(json.dumps(payload_dict).encode()).rstrip(b"=")
    sig = base64.urlsafe_b64encode(b"sig").rstrip(b"=")
    return f"{header.decode()}.{payload.decode()}.{sig.decode()}"


def _mock_omp_subprocess(token: str, returncode: int = 0):
    """Return a context-patched asyncio.create_subprocess_exec that yields *token*."""

    async def _fake_exec(*args, **kwargs):
        proc = AsyncMock()
        proc.returncode = returncode
        proc.communicate = AsyncMock(
            return_value=(token.encode("utf-8"), b"")
        )
        return proc

    return _fake_exec


def _mock_omp_subprocess_error(exc_class: type, message: str = ""):
    """Return a patched asyncio.create_subprocess_exec that raises *exc_class*."""

    async def _fake_exec(*args, **kwargs):
        raise exc_class(message)

    return _fake_exec


# ---------------------------------------------------------------------------
# _decode_jwt_exp
# ---------------------------------------------------------------------------


class TestDecodeJwtExp:
    def test_valid_jwt_returns_exp(self) -> None:
        exp = time.time() + 900
        token = _make_jwt(exp)
        result = _decode_jwt_exp(token)
        assert result is not None
        assert abs(result - exp) < 1.0

    def test_non_jwt_returns_none(self) -> None:
        """A plain string (not 3 dot-separated segments) is not a JWT."""
        assert _decode_jwt_exp("not-a-jwt") is None
        assert _decode_jwt_exp("abc.def") is None  # only 2 segments

    def test_jwt_without_exp_returns_none(self) -> None:
        header = base64.urlsafe_b64encode(json.dumps({"alg": "none"}).encode()).rstrip(b"=")
        payload = base64.urlsafe_b64encode(json.dumps({"sub": "test"}).encode()).rstrip(b"=")
        sig = base64.urlsafe_b64encode(b"sig").rstrip(b"=")
        token = f"{header.decode()}.{payload.decode()}.{sig.decode()}"
        assert _decode_jwt_exp(token) is None

    def test_jwt_with_malformed_payload_returns_none(self) -> None:
        """A JWT with undecodable payload segment returns None."""
        header = base64.urlsafe_b64encode(b'{"alg":"none"}').rstrip(b"=")
        payload = base64.urlsafe_b64encode(b'not{json').rstrip(b"=")
        sig = base64.urlsafe_b64encode(b"sig").rstrip(b"=")
        token = f"{header.decode()}.{payload.decode()}.{sig.decode()}"
        assert _decode_jwt_exp(token) is None


# ---------------------------------------------------------------------------
# resolve_omp_credentials — cache hit
# ---------------------------------------------------------------------------


class TestOmpCacheHit:
    @pytest.mark.asyncio
    async def test_cached_token_reused_within_skew_window(self) -> None:
        """When a valid token is cached and not stale, no omp subprocess call is made."""
        exp = time.time() + 600  # 10 minutes from now — well within skew
        cached_token = _make_jwt(exp)
        auth_mod._OMP_CREDENTIAL_CACHE["kimi-code"] = (cached_token, exp)

        call_count = 0
        original_exec = asyncio.create_subprocess_exec

        async def counting_exec(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return await original_exec(*args, **kwargs)

        with patch("asyncio.create_subprocess_exec", side_effect=counting_exec):
            result = await resolve_omp_credentials("kimi-code", "static-key")

        assert result == cached_token
        assert call_count == 0  # no subprocess call

        # Clean up
        auth_mod._OMP_CREDENTIAL_CACHE.pop("kimi-code", None)

    @pytest.mark.asyncio
    async def test_stale_cache_triggers_refresh(self) -> None:
        """When the cached token is within the skew window, a refresh is triggered."""
        exp = time.time() + 30  # 30s from now — within 60s skew
        stale_token = _make_jwt(exp)
        auth_mod._OMP_CREDENTIAL_CACHE["test-provider"] = (stale_token, exp)

        new_exp = time.time() + 900
        fresh_token = _make_jwt(new_exp)

        with patch(
            "asyncio.create_subprocess_exec",
            side_effect=_mock_omp_subprocess(fresh_token),
        ):
            result = await resolve_omp_credentials("test-provider", "static-key")

        assert result == fresh_token
        assert auth_mod._OMP_CREDENTIAL_CACHE["test-provider"][0] == fresh_token

        # Clean up
        auth_mod._OMP_CREDENTIAL_CACHE.pop("test-provider", None)


# ---------------------------------------------------------------------------
# resolve_omp_credentials — refresh via subprocess
# ---------------------------------------------------------------------------


class TestOmpRefresh:
    @pytest.mark.asyncio
    async def test_fresh_token_is_cached(self) -> None:
        """A freshly fetched JWT is cached with its decoded expiry."""
        auth_mod._OMP_CREDENTIAL_CACHE.pop("my-provider", None)
        exp = time.time() + 900
        fresh_token = _make_jwt(exp)

        with patch(
            "asyncio.create_subprocess_exec",
            side_effect=_mock_omp_subprocess(fresh_token),
        ):
            result = await resolve_omp_credentials("my-provider", "static-key")

        assert result == fresh_token
        cached = auth_mod._OMP_CREDENTIAL_CACHE.get("my-provider")
        assert cached is not None
        assert cached[0] == fresh_token
        assert abs(cached[1] - exp) < 1.0

        # Clean up
        auth_mod._OMP_CREDENTIAL_CACHE.pop("my-provider", None)

    @pytest.mark.asyncio
    async def test_non_jwt_token_gets_conservative_fixed_ttl_cache(self) -> None:
        """A non-JWT credential (opaque plain key, e.g. Anthropic's sk-ant-oat...)
        IS cached, using the conservative fixed TTL fallback rather than a
        decoded expiry — it has no exp claim to read, but caching it briefly
        still avoids spawning an omp subprocess on every single dispatch call."""
        auth_mod._OMP_CREDENTIAL_CACHE.pop("plain-provider", None)
        plain_token = "sk-plain-key-12345"
        before = time.time()

        with patch(
            "asyncio.create_subprocess_exec",
            side_effect=_mock_omp_subprocess(plain_token),
        ):
            result = await resolve_omp_credentials("plain-provider", "static-key")

        assert result == plain_token
        cached = auth_mod._OMP_CREDENTIAL_CACHE.get("plain-provider")
        assert cached is not None
        assert cached[0] == plain_token
        expected_exp = before + auth_mod._OMP_OPAQUE_TOKEN_TTL_SECONDS
        assert abs(cached[1] - expected_exp) < 2.0

        # A second call within the TTL window must hit the cache, not omp again.
        with patch(
            "asyncio.create_subprocess_exec",
            side_effect=_mock_omp_subprocess(plain_token),
        ) as mock_exec:
            result2 = await resolve_omp_credentials("plain-provider", "static-key")
        assert result2 == plain_token
        mock_exec.assert_not_called()

        # Clean up
        auth_mod._OMP_CREDENTIAL_CACHE.pop("plain-provider", None)

    @pytest.mark.asyncio
    async def test_omp_timeout_falls_back_to_static(self) -> None:
        """An omp subprocess timeout falls back to the static api_key."""
        auth_mod._OMP_CREDENTIAL_CACHE.pop("timeout-provider", None)

        with patch(
            "asyncio.create_subprocess_exec",
            side_effect=_mock_omp_subprocess_error(asyncio.TimeoutError),
        ):
            result = await resolve_omp_credentials("timeout-provider", "static-fallback")

        assert result == "static-fallback"

    @pytest.mark.asyncio
    async def test_omp_not_found_falls_back_to_static(self) -> None:
        """When omp is not on PATH, falls back to the static api_key."""
        auth_mod._OMP_CREDENTIAL_CACHE.pop("missing-omp", None)

        with patch(
            "asyncio.create_subprocess_exec",
            side_effect=_mock_omp_subprocess_error(FileNotFoundError),
        ):
            result = await resolve_omp_credentials("missing-omp", "static-fallback")

        assert result == "static-fallback"

    @pytest.mark.asyncio
    async def test_omp_nonzero_exit_falls_back_to_static(self) -> None:
        """An omp nonzero exit code falls back to the static api_key."""
        auth_mod._OMP_CREDENTIAL_CACHE.pop("fail-provider", None)

        with patch(
            "asyncio.create_subprocess_exec",
            side_effect=_mock_omp_subprocess("", returncode=1),
        ):
            result = await resolve_omp_credentials("fail-provider", "static-fallback")

        assert result == "static-fallback"

    @pytest.mark.asyncio
    async def test_omp_empty_output_falls_back_to_static(self) -> None:
        """An omp empty output falls back to the static api_key."""
        auth_mod._OMP_CREDENTIAL_CACHE.pop("empty-provider", None)

        with patch(
            "asyncio.create_subprocess_exec",
            side_effect=_mock_omp_subprocess("", returncode=0),
        ):
            result = await resolve_omp_credentials("empty-provider", "static-fallback")

        assert result == "static-fallback"


# ---------------------------------------------------------------------------
# Config model: omp_provider propagation
# ---------------------------------------------------------------------------


class TestOmpProviderConfig:
    def test_judge_config_with_omp_provider(self) -> None:
        cfg = JudgeConfig(
            base_url="https://api.kimi.com/coding/v1",
            api_key="${KIMI_API_KEY}",
            model="kimi-k3",
            omp_provider="kimi-code",
        )
        assert cfg.omp_provider == "kimi-code"

    def test_judge_config_without_omp_provider(self) -> None:
        cfg = JudgeConfig(
            base_url="https://api.kimi.com/coding/v1",
            api_key="static-key",
            model="kimi-k3",
        )
        assert cfg.omp_provider is None

    def test_judge_as_member_propagates_omp_provider(self) -> None:
        cfg = JudgeConfig(
            base_url="https://api.kimi.com/coding/v1",
            api_key="key",
            model="kimi-k3",
            omp_provider="kimi-code",
        )
        member = cfg.as_member()
        assert member.omp_provider == "kimi-code"

    def test_judge_from_member_propagates_omp_provider(self) -> None:
        member = PanelMember(
            base_url="https://api.kimi.com/coding/v1",
            api_key="key",
            model="kimi-k3",
            label="test",
            omp_provider="kimi-code",
        )
        cfg = JudgeConfig.from_member(member)
        assert cfg.omp_provider == "kimi-code"

    def test_panel_member_with_omp_provider(self) -> None:
        member = PanelMember(
            base_url="https://api.kimi.com/coding/v1",
            api_key="key",
            model="kimi-k3",
            label="test",
            omp_provider="kimi-code",
        )
        assert member.omp_provider == "kimi-code"

    def test_panel_member_without_omp_provider_defaults_none(self) -> None:
        member = PanelMember(
            base_url="https://api.kimi.com/coding/v1",
            api_key="key",
            model="kimi-k3",
            label="test",
        )
        assert member.omp_provider is None


# ---------------------------------------------------------------------------
# Regression: member WITHOUT omp_provider dispatches exactly as before
# ---------------------------------------------------------------------------


class TestOmpRegressionUnaffectedDispatch:
    @pytest.mark.asyncio
    async def test_plain_api_key_dispatch_unaffected(self, mock_router) -> None:
        """A member with auth_type=API_KEY and no omp_provider uses the static
        api_key verbatim — exactly as before the omp feature was added.
        """
        member = PanelMember(
            base_url="https://mock.upstream/v1",
            api_key="static-plain-key",
            model="test-model",
            label="test",
        )
        assert member.omp_provider is None
        assert member.auth_type == AuthType.API_KEY

        mock_router.post("https://mock.upstream/v1/chat/completions").respond(
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        )

        client = UpstreamClient()
        try:
            result = await client.chat_completion(
                member,
                {"messages": [{"role": "user", "content": "hi"}]},
                stream=False,
            )

            assert result["choices"][0]["message"]["content"] == "ok"
            # Verify the request was sent with the static key
            request = mock_router.calls.last.request
            assert request.headers["authorization"] == "Bearer static-plain-key"
        finally:
            await client.aclose()

    @pytest.mark.asyncio
    async def test_omp_provider_resolves_dynamically(self, mock_router) -> None:
        """A member with omp_provider set resolves the credential dynamically
        and uses it in the Authorization header.
        """
        exp = time.time() + 900
        omp_token = _make_jwt(exp)

        member = PanelMember(
            base_url="https://mock.upstream/v1",
            api_key="static-fallback-key",
            model="test-model",
            label="test",
            omp_provider="kimi-code",
        )

        mock_router.post("https://mock.upstream/v1/chat/completions").respond(
            json={
                "id": "chatcmpl-2",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        )

        with patch(
            "openfusion.auth._fetch_omp_token",
            new_callable=AsyncMock,
            return_value=omp_token,
        ) as mock_fetch:
            client = UpstreamClient()
            try:
                result = await client.chat_completion(
                    member,
                    {"messages": [{"role": "user", "content": "hi"}]},
                    stream=False,
                )

                assert result["choices"][0]["message"]["content"] == "ok"
                mock_fetch.assert_called_once_with("kimi-code")
                request = mock_router.calls.last.request
                assert request.headers["authorization"] == f"Bearer {omp_token}"
            finally:
                await client.aclose()

        # Clean up
        auth_mod._OMP_CREDENTIAL_CACHE.pop("kimi-code", None)
