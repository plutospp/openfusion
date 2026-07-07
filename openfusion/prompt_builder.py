"""Shared prompt building helpers — extract system instructions and render message transcripts.

Used by synthesize.build_judge_messages, ranked.build_ranking_messages,
panel._build_revision_messages, and the L2 packet builder so the F1/F2 fixes
(system-prompt forwarding + role-labeled transcripts) land in one place.
"""

from __future__ import annotations

from typing import Any

_ROLE_LABELS: dict[str, str] = {
    "user": "User",
    "assistant": "Assistant",
    "tool": "Tool",
}


def _extract_text(content: Any) -> str:
    """Extract plain text from a string or an OpenAI content array.

    Only ``{'type': 'text', 'text': ...}`` parts are kept; image, audio,
    tool-result, and other typed parts are silently skipped (not repr'd).
    Returns ``""`` for any other type.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and part.get("type") == "text" and "text" in part
        )
    return ""


def extract_system_instructions(messages: list[dict[str, Any]]) -> str:
    """Return the concatenated text of all ``role == 'system'`` messages.

    Multiple system messages (e.g. from an injected-context pattern) are joined
    with a blank line between them.  Returns ``""`` when there are none.
    """
    parts = [
        _extract_text(m.get("content", ""))
        for m in messages
        if m.get("role") == "system"
    ]
    return "\n\n".join(p for p in parts if p)


def render_transcript(messages: list[dict[str, Any]]) -> str:
    """Label each non-system message by role and extract text from content arrays.

    Roles are mapped: ``user`` → ``User:``, ``assistant`` → ``Assistant:``,
    ``tool`` → ``Tool:``, anything else → title-cased.
    Only text parts are kept from content arrays; image/audio/tool parts are
    skipped entirely (not repr'd).  Empty messages are omitted.
    """
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "")
        if role == "system":
            continue
        label = _ROLE_LABELS.get(role, role.capitalize())
        text = _extract_text(msg.get("content", ""))
        if text:
            lines.append(f"{label}: {text}")
    return "\n\n".join(lines)
