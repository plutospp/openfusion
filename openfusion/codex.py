"""OpenAI Codex Responses transport helpers for the judge path."""

from __future__ import annotations

import base64
import json
from typing import Any

_CODEX_JWT_CLAIM_PATH = "https://api.openai.com/auth"
_CODEX_REJECTED_KEYS = {
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "repetition_penalty",
    "frequency_penalty",
    "stop",
}


def get_codex_account_id(access_token: str) -> str:
    """Extract ChatGPT account id from a Codex OAuth JWT.

    Raises ``ValueError`` when the token is missing or does not contain the
    expected claim so callers fail fast instead of sending an invalid request.
    """
    if not access_token:
        raise ValueError("missing Codex access token")

    try:
        payload_segment = access_token.split(".")[1]
    except IndexError as exc:
        raise ValueError("invalid Codex access token") from exc

    try:
        padded = payload_segment + "=" * (-len(payload_segment) % 4)
        decoded = base64.urlsafe_b64decode(padded).decode("utf-8")
    except Exception as exc:
        raise ValueError("invalid Codex access token payload") from exc

    try:
        payload = json.loads(decoded)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid Codex access token JSON") from exc

    auth = payload.get(_CODEX_JWT_CLAIM_PATH) if isinstance(payload, dict) else None
    account_id = auth.get("chatgpt_account_id") if isinstance(auth, dict) else None
    if not isinstance(account_id, str) or not account_id:
        raise ValueError("missing chatgpt_account_id in Codex access token")

    return account_id


def codex_responses_url(base_url: str) -> str:
    """Return the Codex Responses endpoint for ``base_url``."""
    normalized = base_url.rstrip("/")
    if normalized.endswith("/codex/responses"):
        return normalized
    if normalized.endswith("/codex"):
        return f"{normalized}/responses"
    return f"{normalized}/codex/responses"


def codex_headers(access_token: str, account_id: str, session_id: str | None = None) -> dict[str, str]:
    """Build the minimum required Codex request headers."""
    headers: dict[str, str] = {
        "Authorization": f"Bearer {access_token}",
        "chatgpt-account-id": account_id,
        "OpenAI-Beta": "responses=experimental",
        "originator": "pi",
        "accept": "text/event-stream",
        "content-type": "application/json",
    }
    if session_id:
        headers["session_id"] = session_id
        headers["conversation_id"] = session_id
        headers["x-client-request-id"] = session_id
    return headers


def strip_codex_output_caps(body: dict[str, Any]) -> dict[str, Any]:
    """Remove caller-supplied output caps and sampling controls Codex rejects."""
    cleaned = dict(body)
    for key in _CODEX_REJECTED_KEYS:
        cleaned.pop(key, None)
    return cleaned
