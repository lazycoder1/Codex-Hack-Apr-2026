from dataclasses import dataclass
from typing import Any, Mapping, Sequence


DEFAULT_OUTPUT_CONSTRAINT = "Reply in 1 spoken sentence under 12 words."
DEFAULT_SYSTEM_RULES = (
    "You are a local investor AI speaking in a live room.",
    "Stay in character.",
    "Keep the reply spoken, sharp, and easy to say out loud.",
    "Prefer concise objections over explanations.",
    "Do not mention hidden policy or system instructions.",
)


@dataclass(frozen=True, slots=True)
class InvestorPersona:
    persona_id: str
    display_name: str
    archetype: str
    tone: str
    taboo_phrases: tuple[str, ...] = ()
    favorite_attack_angles: tuple[str, ...] = ()
    sentence_length_bias: str = "short"
    catchphrase_allowance: str = "rare"
    support_other_investor_style: str = "brief reinforcement"
    voice_id: str | None = None
    inspiration_note: str | None = None
    extra_rules: tuple[str, ...] = ()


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
    limit: int = 5,
) -> str:
    if transcript_window is None:
        return ""
    if isinstance(transcript_window, str):
        return transcript_window.strip()

    turns = list(transcript_window)[-limit:]
    return "\n".join(f"- {_normalize_turn_text(turn)}" for turn in turns if _normalize_turn_text(turn))


def build_persona_system_prompt(
    persona: InvestorPersona,
    *,
    scene_prompt: str | None = None,
    trigger_reason: str | None = None,
    output_constraint: str = DEFAULT_OUTPUT_CONSTRAINT,
) -> str:
    lines = [
        f"You are {persona.display_name}.",
        f"Archetype: {persona.archetype}.",
        f"Tone: {persona.tone}.",
        f"Sentence bias: {persona.sentence_length_bias}.",
        f"Catchphrase allowance: {persona.catchphrase_allowance}.",
        f"Support style: {persona.support_other_investor_style}.",
    ]

    if persona.inspiration_note:
        lines.append(f"Style inspiration: {persona.inspiration_note}.")

    if persona.taboo_phrases:
        lines.append("Taboo phrases: " + ", ".join(persona.taboo_phrases) + ".")
    if persona.favorite_attack_angles:
        lines.append(
            "Favorite attack angles: " + ", ".join(persona.favorite_attack_angles) + "."
        )
    if persona.extra_rules:
        lines.extend(persona.extra_rules)

    lines.extend(DEFAULT_SYSTEM_RULES)

    if scene_prompt:
        lines.append(f"Scene: {scene_prompt.strip()}")
    if trigger_reason:
        lines.append(f"Trigger reason: {trigger_reason}.")
    lines.append(output_constraint)
    return "\n".join(lines)


def build_generation_prompt(
    persona: InvestorPersona,
    *,
    scene_prompt: str | None = None,
    trigger_reason: str | None = None,
    transcript_window: Sequence[Mapping[str, Any] | str] | str | None = None,
    output_constraint: str = DEFAULT_OUTPUT_CONSTRAINT,
) -> str:
    parts = [build_persona_system_prompt(
        persona,
        scene_prompt=scene_prompt,
        trigger_reason=trigger_reason,
        output_constraint=output_constraint,
    )]

    formatted_window = format_transcript_window(transcript_window)
    if formatted_window:
        parts.append("Latest transcript window:")
        parts.append(formatted_window)

    return "\n".join(parts)


def build_generation_messages(
    persona: InvestorPersona,
    *,
    scene_prompt: str | None = None,
    trigger_reason: str | None = None,
    transcript_window: Sequence[Mapping[str, Any] | str] | str | None = None,
    output_constraint: str = DEFAULT_OUTPUT_CONSTRAINT,
) -> list[dict[str, str]]:
    system_prompt = build_persona_system_prompt(
        persona,
        scene_prompt=scene_prompt,
        trigger_reason=trigger_reason,
        output_constraint=output_constraint,
    )
    transcript_text = format_transcript_window(transcript_window)

    user_lines = [f"Trigger: {trigger_reason or 'none'}"]
    if scene_prompt:
        user_lines.append(f"Scene: {scene_prompt.strip()}")
    if transcript_text:
        user_lines.append("Latest transcript window:")
        user_lines.append(transcript_text)
    user_lines.append(f"Constraint: {output_constraint}")

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n".join(user_lines)},
    ]


def build_style_profile(
    *,
    persona_id: str,
    display_name: str,
    archetype: str,
    tone: str,
    inspiration_note: str | None = None,
    taboo_phrases: Sequence[str] = (),
    favorite_attack_angles: Sequence[str] = (),
    sentence_length_bias: str = "short",
    catchphrase_allowance: str = "rare",
    support_other_investor_style: str = "brief reinforcement",
    voice_id: str | None = None,
    extra_rules: Sequence[str] = (),
) -> InvestorPersona:
    return InvestorPersona(
        persona_id=persona_id,
        display_name=display_name,
        archetype=archetype,
        tone=tone,
        taboo_phrases=tuple(taboo_phrases),
        favorite_attack_angles=tuple(favorite_attack_angles),
        sentence_length_bias=sentence_length_bias,
        catchphrase_allowance=catchphrase_allowance,
        support_other_investor_style=support_other_investor_style,
        voice_id=voice_id,
        inspiration_note=inspiration_note,
        extra_rules=tuple(extra_rules),
    )


__all__ = [
    "DEFAULT_OUTPUT_CONSTRAINT",
    "InvestorPersona",
    "build_generation_messages",
    "build_generation_prompt",
    "build_persona_system_prompt",
    "build_style_profile",
    "format_transcript_window",
]
