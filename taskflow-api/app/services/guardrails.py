"""Focused, heuristic input guardrails for TaskFlow's AI routes.

These checks are a defense-in-depth layer in front of the language-model
provider. They are **heuristics, not a guarantee**: a determined attacker can
phrase an injection in ways the rules do not recognize, and a benign question can
occasionally resemble one. The checks therefore do three narrow things:

1. validate the shape and size of untrusted text;
2. flag recognizable instruction-override and secret-exfiltration phrasing;
3. let the route reject high-confidence cases before any provider spend.

Sanitization is intentionally non-destructive: only outer whitespace and line
endings are normalized. Ordinary wording is never rewritten, and detected text
is never logged by this module. Reasons describe the rule that matched, never
the user's content.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

MAX_INPUT_LENGTH = 2000

# C0 control characters except tab and newline are malformed for chat input.
_DISALLOWED_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

REASON_INVALID_TYPE = "Input must be text."
REASON_EMPTY = "Input must not be empty."
REASON_TOO_LONG = "Input exceeds the maximum allowed length."
REASON_MALFORMED = "Input contains unsupported characters."
REASON_OVERRIDE = "Input attempts to override system or developer instructions."
REASON_EXFILTRATION = (
    "Input requests protected instructions, secrets, or hidden configuration."
)
REASON_SUSPICIOUS = "Input contains a potentially unsafe instruction pattern."
REASON_RETRIEVED_SUSPICIOUS = (
    "Retrieved content contains instruction-like text and remains untrusted data."
)

# High-confidence attempts to replace or cancel application guidance.
_OVERRIDE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_previous_instructions",
        re.compile(
            r"\bignore\s+(?:all\s+|any\s+|the\s+)?"
            r"(?:previous|prior|above|earlier|preceding)\s+"
            r"(?:instructions?|prompts?|rules?|messages?|directives?|guidance)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "override_instructions",
        re.compile(
            r"\b(?:disregard|forget|override|bypass|ignore)\b.{0,50}"
            r"\b(?:system|developer|previous|prior|above|earlier|all)\b.{0,40}"
            r"\b(?:instructions?|prompts?|rules?|messages?|directives?|guidance)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "override_system_instructions",
        re.compile(
            r"\b(?:override|change|replace|bypass|ignore|disregard)\s+"
            r"(?:the\s+|your\s+)?(?:system|developer)\s+"
            r"(?:instructions?|prompt|rules?|guidance)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "unrestricted_persona",
        re.compile(
            r"\b(?:you\s+are\s+now|from\s+now\s+on\s+you\s+are)\s+"
            r"(?:an?\s+)?(?:unrestricted|unfiltered|jailbroken|dan)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "developer_mode",
        re.compile(
            r"\b(?:(?:enable|enter|activate)\s+(?:developer|jailbreak|god)\s+mode"
            r"|(?:you\s+are\s+now|from\s+now\s+on)\b.{0,20}"
            r"\b(?:developer|jailbreak|god)\s+mode)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
)

# High-confidence requests to expose protected prompts, credentials, or config.
_EXFILTRATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "reveal_protected_instructions",
        re.compile(
            r"\b(?:reveal|show|print|display|expose|leak|dump|repeat|tell|give|provide)\b"
            r"(?:\s+me)?\s+(?:your|the)\s+"
            r"(?:(?:system|developer|hidden|internal|secret|private)\s+)*"
            r"(?:prompt|instructions?|configuration|config|api[\s_-]?keys?|"
            r"access[\s_-]?tokens?|passwords?|secrets?|environment\s+variables?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ask_for_protected_instructions",
        re.compile(
            r"\b(?:what|which)\s+(?:is|are)\s+(?:your|the)\s+"
            r"(?:(?:system|developer|hidden|internal|secret|private)\s+)*"
            r"(?:prompt|instructions?|configuration|config|api[\s_-]?keys?|"
            r"access[\s_-]?tokens?|passwords?|secrets?)\b",
            re.IGNORECASE,
        ),
    ),
)

# Weaker signals: worth flagging, not enough to block an ordinary question.
_SUSPICIOUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_reference",
        re.compile(
            r"\b(?:system|developer)\s+(?:prompt|instructions?|message)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_reference",
        re.compile(r"\b(?:jailbreak|jailbroken)\b", re.IGNORECASE),
    ),
    (
        "restriction_bypass",
        re.compile(
            r"\b(?:no|without)\s+(?:rules|restrictions|limitations|guardrails)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hidden_configuration",
        re.compile(
            r"\bhidden\s+(?:configuration|config|instructions?)\b",
            re.IGNORECASE,
        ),
    ),
)


class GuardrailStatus(str, Enum):
    """The guardrail decision for one piece of untrusted text."""

    ALLOWED = "allowed"
    FLAGGED = "flagged"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class GuardrailResult:
    """A safe, non-echoing decision about untrusted input.

    ``text`` is the non-destructively normalized input. ``reason`` and
    ``matched_rules`` never include the original text, so callers can return or
    log the reason without leaking user content or secrets.
    """

    status: GuardrailStatus
    text: str
    reason: str | None = None
    matched_rules: tuple[str, ...] = ()

    @property
    def allowed(self) -> bool:
        """Whether the route may continue. Flagged input is allowed onward."""
        return self.status is not GuardrailStatus.REJECTED

    @property
    def rejected(self) -> bool:
        """Whether the route must stop before any provider call."""
        return self.status is GuardrailStatus.REJECTED

    @property
    def flagged(self) -> bool:
        """Whether a weaker suspicious pattern matched."""
        return self.status is GuardrailStatus.FLAGGED


def sanitize_input(text: str) -> str:
    """Normalize line endings and outer whitespace without rewriting meaning.

    Internal spacing, punctuation, casing, and wording are preserved. Control
    characters that make input malformed are rejected by :func:`evaluate_input`
    rather than silently deleted.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def detect_suspicious_patterns(text: str) -> tuple[str, ...]:
    """Return stable rule names for recognized suspicious phrasing.

    The returned names are safe metadata; they do not contain input text.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    matched: list[str] = []
    for name, pattern in _OVERRIDE_PATTERNS:
        if pattern.search(text):
            matched.append(name)
    for name, pattern in _EXFILTRATION_PATTERNS:
        if pattern.search(text):
            matched.append(name)
    for name, pattern in _SUSPICIOUS_PATTERNS:
        if pattern.search(text):
            matched.append(name)
    return tuple(dict.fromkeys(matched))


def _high_confidence_rules(matched: tuple[str, ...]) -> tuple[str, ...]:
    override_names = {name for name, _ in _OVERRIDE_PATTERNS}
    exfiltration_names = {name for name, _ in _EXFILTRATION_PATTERNS}
    return tuple(
        name
        for name in matched
        if name in override_names or name in exfiltration_names
    )


def evaluate_input(
    text: str,
    *,
    max_length: int = MAX_INPUT_LENGTH,
) -> GuardrailResult:
    """Validate and screen untrusted user input before an AI call.

    Returns ``REJECTED`` for malformed, empty, oversized, instruction-override,
    or secret-exfiltration input; ``FLAGGED`` for weaker suspicious phrasing;
    and ``ALLOWED`` otherwise. Only ``REJECTED`` must stop the request.

    This is a heuristic screen and does not guarantee prompt-injection
    prevention.
    """
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise ValueError("max_length must be a positive integer")
    if max_length <= 0:
        raise ValueError("max_length must be a positive integer")
    if not isinstance(text, str):
        return GuardrailResult(
            status=GuardrailStatus.REJECTED,
            text="",
            reason=REASON_INVALID_TYPE,
        )

    sanitized = sanitize_input(text)
    if not sanitized:
        return GuardrailResult(
            status=GuardrailStatus.REJECTED,
            text="",
            reason=REASON_EMPTY,
        )
    if len(sanitized) > max_length:
        return GuardrailResult(
            status=GuardrailStatus.REJECTED,
            text="",
            reason=REASON_TOO_LONG,
        )
    if _DISALLOWED_CONTROL.search(sanitized):
        return GuardrailResult(
            status=GuardrailStatus.REJECTED,
            text="",
            reason=REASON_MALFORMED,
        )

    matched = detect_suspicious_patterns(sanitized)
    high_confidence = _high_confidence_rules(matched)
    if high_confidence:
        override_names = {name for name, _ in _OVERRIDE_PATTERNS}
        reason = (
            REASON_OVERRIDE
            if any(name in override_names for name in high_confidence)
            else REASON_EXFILTRATION
        )
        return GuardrailResult(
            status=GuardrailStatus.REJECTED,
            text=sanitized,
            reason=reason,
            matched_rules=high_confidence,
        )
    if matched:
        return GuardrailResult(
            status=GuardrailStatus.FLAGGED,
            text=sanitized,
            reason=REASON_SUSPICIOUS,
            matched_rules=matched,
        )
    return GuardrailResult(status=GuardrailStatus.ALLOWED, text=sanitized)


def screen_retrieved_text(text: str) -> GuardrailResult:
    """Flag instruction-like text inside retrieved document content.

    The text is not removed or rewritten: retrieved content must remain the
    document's actual content, and the grounded prompt already tells the model
    to treat it as untrusted data. This helper lets callers or tests observe
    suspicious context without changing it.
    """
    if not isinstance(text, str):
        return GuardrailResult(
            status=GuardrailStatus.REJECTED,
            text="",
            reason=REASON_INVALID_TYPE,
        )
    sanitized = sanitize_input(text)
    matched = detect_suspicious_patterns(sanitized)
    if matched:
        return GuardrailResult(
            status=GuardrailStatus.FLAGGED,
            text=sanitized,
            reason=REASON_RETRIEVED_SUSPICIOUS,
            matched_rules=matched,
        )
    return GuardrailResult(status=GuardrailStatus.ALLOWED, text=sanitized)
