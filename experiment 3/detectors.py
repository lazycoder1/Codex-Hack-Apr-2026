import re
from dataclasses import dataclass, field
from typing import Sequence


DEFAULT_STOP_TERMS = (
    "stop",
    "shut up",
    "keep quiet",
    "be quiet",
    "enough",
    "that's it",
    "stay low",
)
DEFAULT_WAKE_TERMS = (
    "come back",
    "answer",
    "help",
    "respond",
    "talk",
    "speak",
    "wake up",
)
DEFAULT_ROLE_TERMS = ("investor", "operator", "codex")
DEFAULT_GENERIC_ADDRESS_VERBS = ("answer", "summarize", "explain", "repeat", "respond", "help")


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    names: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    role_terms: tuple[str, ...] = DEFAULT_ROLE_TERMS
    stop_terms: tuple[str, ...] = DEFAULT_STOP_TERMS
    wake_terms: tuple[str, ...] = DEFAULT_WAKE_TERMS
    generic_address_verbs: tuple[str, ...] = DEFAULT_GENERIC_ADDRESS_VERBS


@dataclass(frozen=True, slots=True)
class DetectionResult:
    kind: str
    matched_text: str
    confidence: float
    normalized_text: str
    reason: str | None = None
    triggered_by: str | None = None


@dataclass(frozen=True, slots=True)
class FastLaneDetections:
    stop: DetectionResult | None = None
    wake: DetectionResult | None = None
    direct_address: DetectionResult | None = None


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    escaped = re.escape(normalize_text(phrase))
    return re.compile(rf"(?<!\w){escaped}(?!\w)")


def _matched_phrase(text: str, phrases: Sequence[str]) -> str | None:
    normalized = normalize_text(text)
    for phrase in phrases:
        if _phrase_pattern(phrase).search(normalized):
            return phrase
    return None


def _word_pattern(word: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(word.lower())}(?!\w)")


def _has_any_word(text: str, words: Sequence[str]) -> str | None:
    normalized = normalize_text(text)
    for word in words:
        if _word_pattern(word).search(normalized):
            return word
    return None


def detect_stop(text: str, config: DetectorConfig = DetectorConfig()) -> DetectionResult | None:
    normalized = normalize_text(text)

    phrase = _matched_phrase(normalized, config.stop_terms[1:])
    if phrase is not None:
        return DetectionResult(
            kind="stop",
            matched_text=phrase,
            confidence=0.98,
            normalized_text=normalized,
            reason="explicit_stop_command",
            triggered_by=phrase,
        )

    if not _word_pattern("stop").search(normalized):
        return None

    blocked_followups = (
        "stop talking",
        "stop saying",
        "stop discussing",
        "stop mentioning",
        "stop by",
        "stopped",
        "stopping",
    )
    if any(normalized.startswith(blocked) or f" {blocked} " in f" {normalized} " for blocked in blocked_followups):
        return None

    if normalized.startswith("stop") or normalized.startswith("please stop") or " stop now" in f" {normalized} ":
        return DetectionResult(
            kind="stop",
            matched_text="stop",
            confidence=0.9,
            normalized_text=normalized,
            reason="explicit_stop_command",
            triggered_by="stop",
        )

    if any(cue in normalized for cue in ("shut this down", "cut it out", "quit it")):
        return DetectionResult(
            kind="stop",
            matched_text="stop",
            confidence=0.84,
            normalized_text=normalized,
            reason="explicit_stop_command",
            triggered_by="stop",
        )

    return None


def detect_wake(text: str, config: DetectorConfig = DetectorConfig()) -> DetectionResult | None:
    normalized = normalize_text(text)
    wake_patterns: list[tuple[str, re.Pattern[str], float]] = [
        ("come back", re.compile(r"(?<!\w)come back(?!\w)"), 0.96),
        ("wake up", re.compile(r"(?<!\w)wake up(?!\w)"), 0.96),
        ("answer", re.compile(r"^(?:please\s+)?answer(?:\s+(?:me|this|that|now|here))?(?:[!?.,]|$)"), 0.91),
        ("respond", re.compile(r"^(?:please\s+)?respond(?:\s+(?:now|here|to me|to this))?(?:[!?.,]|$)"), 0.9),
        ("talk", re.compile(r"^(?:please\s+)?talk(?:\s+(?:now|back|to me))?(?:[!?.,]|$)"), 0.88),
        ("speak", re.compile(r"^(?:please\s+)?speak(?:\s+(?:now|up|to me))?(?:[!?.,]|$)"), 0.88),
        ("help", re.compile(r"^(?:please\s+)?(?:can you\s+)?help(?:\s+(?:me|us))?(?:[!?.,]|$)"), 0.84),
    ]

    for phrase, pattern, confidence in wake_patterns:
        if not pattern.search(normalized):
            continue
        return DetectionResult(
            kind="wake",
            matched_text=phrase,
            confidence=confidence,
            normalized_text=normalized,
            reason="explicit_wake_intent",
            triggered_by=phrase,
        )

    return None


def detect_direct_address(
    text: str,
    config: DetectorConfig = DetectorConfig(),
) -> DetectionResult | None:
    normalized = normalize_text(text)
    vocatives = tuple(config.names) + tuple(config.aliases) + tuple(config.role_terms)

    for term in vocatives:
        if not term:
            continue
        pattern = re.compile(
            rf"(^|[\s,;:]){re.escape(term.lower())}([,!?]|\s+|$)"
        )
        if pattern.search(normalized):
            return DetectionResult(
                kind="direct_address",
                matched_text=term,
                confidence=0.93 if term in config.names or term in config.aliases else 0.86,
                normalized_text=normalized,
                reason="vocative_address",
                triggered_by=term,
            )

    if _has_any_word(normalized, config.generic_address_verbs) is None:
        return None

    request_starters = (
        "can you",
        "could you",
        "would you",
        "will you",
        "do you",
        "can we",
        "could we",
    )
    if not normalized.startswith(request_starters):
        if not any(normalized.startswith(prefix) for prefix in ("you ", "hey you", "tell me", "walk me through")):
            return None

    word_count = len(normalized.split())
    if word_count > 20:
        return None

    return DetectionResult(
        kind="direct_address",
        matched_text=normalized,
        confidence=0.8,
        normalized_text=normalized,
        reason="generic_direct_request",
        triggered_by="request_form",
    )


def detect_fast_lane_controls(
    text: str,
    config: DetectorConfig = DetectorConfig(),
) -> FastLaneDetections:
    return FastLaneDetections(
        stop=detect_stop(text, config=config),
        wake=detect_wake(text, config=config),
        direct_address=detect_direct_address(text, config=config),
    )


__all__ = [
    "DEFAULT_GENERIC_ADDRESS_VERBS",
    "DEFAULT_ROLE_TERMS",
    "DEFAULT_STOP_TERMS",
    "DEFAULT_WAKE_TERMS",
    "DetectionResult",
    "DetectorConfig",
    "FastLaneDetections",
    "detect_direct_address",
    "detect_fast_lane_controls",
    "detect_stop",
    "detect_wake",
    "normalize_text",
]
