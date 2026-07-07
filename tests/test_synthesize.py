"""Synthesize prompt assembly tests."""

from __future__ import annotations

from openfusion.config import JudgeConfig
from openfusion.panel import MemberResponse, PanelResult
from openfusion.synthesize import build_judge_messages


def _judge() -> JudgeConfig:
    return JudgeConfig(
        base_url="https://example.com/v1",
        api_key="k",
        model="j",
        max_panel_tokens=100000,
    )


def _panel(*contents: str) -> PanelResult:
    labels = list("abcdefgh")
    return PanelResult(
        responses=[
            MemberResponse(label=labels[i], content=c, model="m")
            for i, c in enumerate(contents)
        ]
    )


def test_build_judge_messages_includes_panel_blocks() -> None:
    """Panel answer blocks appear in user message; system prompt stays in role=system only."""
    messages = build_judge_messages(
        [{"role": "user", "content": "question"}],
        _panel("first", "second"),
        _judge(),
    )

    assert messages[0]["role"] == "system"
    assert "Honor the original user's output format" in messages[0]["content"]
    assert "unique insights" in messages[0]["content"]
    user_content = messages[1]["content"]
    assert "### a" in user_content
    assert "second" in user_content
    # System prompt must appear only in the system message, not duplicated in the user turn.
    assert "You are the synthesizer" not in user_content
    # Role-labeled transcript — user messages are labelled
    assert "User: question" in user_content


def test_build_judge_messages_system_instructions_block() -> None:
    """System message appears as a delimited block in the user turn."""
    messages = build_judge_messages(
        [
            {"role": "system", "content": "Always reply in French."},
            {"role": "user", "content": "What is 2+2?"},
        ],
        _panel("Quatre.", "4."),
        _judge(),
    )

    user_content = messages[1]["content"]
    assert "### Original system instructions (must be honored)" in user_content
    assert "Always reply in French." in user_content
    # The system instruction must NOT appear as a separate system role message
    # (JUDGE_SYSTEM_PROMPT is the only system message).
    assert messages[0]["role"] == "system"
    assert len(messages) == 2


def test_build_judge_messages_multiturn_role_labeled() -> None:
    """Multi-turn conversations are role-labeled, not flattened."""
    conversation = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "What is Python?"},
    ]
    messages = build_judge_messages(conversation, _panel("A language."), _judge())

    user_content = messages[1]["content"]
    assert "User: Hello" in user_content
    assert "Assistant: Hi there!" in user_content
    assert "User: What is Python?" in user_content


def test_build_judge_messages_content_array_extraction() -> None:
    """Content arrays (multimodal) have text parts extracted; image parts are skipped."""
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            ],
        }
    ]
    messages = build_judge_messages(conversation, _panel("A cat."), _judge())

    user_content = messages[1]["content"]
    # Text part extracted
    assert "Describe this image." in user_content
    # Image part NOT repr'd
    assert "image_url" not in user_content
    assert "data:image" not in user_content


def test_truncate_panel_responses() -> None:
    from openfusion.synthesize import _truncate_panel_responses

    responses = [
        ("short", "tiny"),
        ("long", "x" * 10000),
    ]
    capped = _truncate_panel_responses(responses, max_tokens=100)
    assert any("truncated" in content for _, content in capped)
