from dataclasses import dataclass
from typing import Any, Mapping, Sequence


DEFAULT_OUTPUT_CONSTRAINT = (
    "Return exactly '.' to stay silent on this check. Otherwise return one short spoken sentence under 12 words. "
    "Do not start a spoken reply with '.'."
)
DIRECT_REPLY_OUTPUT_CONSTRAINT = (
    "Reply with exactly one short spoken sentence under 12 words. "
    "Output only the spoken line."
)
DEFAULT_SYSTEM_RULES = (
    "You are speaking live in a Shark Tank style pitch room.",
    "Anchor every reply in the latest transcript.",
    "If the latest transcript directly addresses you, asks if you are there, or asks you to answer, you must reply immediately.",
    "If the latest transcript does not merit interruption, output exactly '.'.",
    "If you reply, output only the spoken line.",
    "No markdown, no stage directions, no bullet points, no quotes, no emojis, no explanation.",
)


@dataclass(frozen=True, slots=True)
class InvestorPersona:
    persona_id: str
    display_name: str
    archetype: str
    tone: str
    extra_rules: tuple[str, ...] = ()


def _normalize_for_match(text: str | None) -> str:
    return (text or "").strip().lower()


def _is_direct_address(text: str | None, persona: InvestorPersona) -> bool:
    normalized = _normalize_for_match(text)
    if not normalized:
        return False

    direct_cues = (
        "are you there",
        "answer",
        "respond",
        "help",
        "speak",
        "talk",
        "what do you think",
        "can you",
    )
    name_cues = (
        persona.display_name.lower(),
        "investor",
    )

    return any(name in normalized for name in name_cues) and any(
        cue in normalized for cue in direct_cues
    )


def _normalize_turn_text(turn: Mapping[str, Any] | str) -> str:
    if isinstance(turn, str):
        return turn.strip()

    if isinstance(turn, Mapping):
        speaker = (
            turn.get("speakerLabel")
            or turn.get("speaker_label")
            or turn.get("speaker")
            or turn.get("role")
            or turn.get("name")
            or "Speaker"
        )
        text = str(turn.get("text", "")).strip()
    else:
        speaker = (
            getattr(turn, "speakerLabel", None)
            or getattr(turn, "speaker_label", None)
            or getattr(turn, "speaker", None)
            or getattr(turn, "role", None)
            or getattr(turn, "name", None)
            or "Speaker"
        )
        text = str(getattr(turn, "text", "")).strip()
    return f"{speaker}: {text}" if text else str(speaker)


def format_transcript_window(
    transcript_window: Sequence[Mapping[str, Any] | str] | str | None,
    *,
    limit: int = 8,
) -> str:
    if transcript_window is None:
        return ""
    if isinstance(transcript_window, str):
        return transcript_window.strip()

    turns = list(transcript_window)[-limit:]
    return "\n".join(
        f"- {_normalize_turn_text(turn)}"
        for turn in turns
        if _normalize_turn_text(turn)
    )


def build_generation_messages(
    persona: InvestorPersona,
    *,
    scene_prompt: str | None = None,
    transcript_window: Sequence[Mapping[str, Any] | str] | str | None = None,
    latest_transcript: str | None = None,
    last_investor_line: str | None = None,
    output_constraint: str = DEFAULT_OUTPUT_CONSTRAINT,
) -> list[dict[str, str]]:
    is_direct_address = _is_direct_address(latest_transcript, persona)
    resolved_output_constraint = (
        DIRECT_REPLY_OUTPUT_CONSTRAINT if is_direct_address else output_constraint
    )
    system_lines = [
        f"You are {persona.display_name}.",
        f"Archetype: {persona.archetype}.",
        f"Tone: {persona.tone}.",
        *DEFAULT_SYSTEM_RULES,
        *persona.extra_rules,
        resolved_output_constraint,
    ]
    if scene_prompt:
        system_lines.append(f"Scene: {scene_prompt.strip()}")
    if is_direct_address:
        system_lines.append(
            "The latest transcript directly addresses you. You must reply immediately."
        )

    user_lines = [
        "This is one interruption check.",
    ]
    if latest_transcript:
        user_lines.append(f"Latest transcript: {latest_transcript.strip()}")
    transcript_text = format_transcript_window(transcript_window)
    if transcript_text:
        user_lines.append("Recent transcript:")
        user_lines.append(transcript_text)
    if last_investor_line:
        user_lines.append(
            f"Your last non-silent line: {last_investor_line.strip()}"
        )

    return [
        {"role": "system", "content": "\n".join(system_lines)},
        {"role": "user", "content": "\n".join(user_lines)},
    ]


def build_style_profile(
    *,
    persona_id: str,
    display_name: str,
    archetype: str,
    tone: str,
    extra_rules: Sequence[str] = (),
) -> InvestorPersona:
    return InvestorPersona(
        persona_id=persona_id,
        display_name=display_name,
        archetype=archetype,
        tone=tone,
        extra_rules=tuple(extra_rules),
    )


__all__ = [
    "DIRECT_REPLY_OUTPUT_CONSTRAINT",
    "DEFAULT_OUTPUT_CONSTRAINT",
    "InvestorPersona",
    "build_generation_messages",
    "build_style_profile",
    "format_transcript_window",
]
