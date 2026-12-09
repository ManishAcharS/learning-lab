"""Reusable text normalization for extracted document content.

Normalization is deliberately separate from extraction so callers can reuse
either step. The function accepts arbitrary extracted text and produces clean,
stable plain text for downstream processing while preserving paragraphs,
Unicode, punctuation, and Markdown structure where practical.
"""

from __future__ import annotations

import re

_HORIZONTAL_WHITESPACE = re.compile(r"[ \t]+")

# Directional formatting characters can make untrusted text display in a
# misleading order. They carry no visible content, so they are removed.
_BIDI_CONTROLS = frozenset(
    "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)


def _remove_disallowed_controls(text: str) -> str:
    """Drop control characters except the newline and tab we handle below.

    Extracted PDF text can contain form feeds, replacement controls, and other
    non-printing bytes. Keeping only ``\\n`` and ``\\t`` avoids control
    characters reaching JSON responses or downstream consumers. Bidirectional
    overrides and marks are dropped so untrusted text cannot spoof display
    order.
    """
    return "".join(
        char
        for char in text
        if char in "\n\t"
        or (
            char not in _BIDI_CONTROLS
            and not (ord(char) < 32 or 127 <= ord(char) <= 159)
        )
    )


def _is_fence(line: str) -> bool:
    """Return whether a line opens or closes a fenced Markdown code block."""
    candidate = line.lstrip(" \t")
    return candidate.startswith("```") or candidate.startswith("~~~")


def _collapse_line(line: str) -> str:
    """Collapse horizontal whitespace while keeping leading indentation.

    Leading spaces and tabs carry meaning in Markdown lists and indented code,
    so they are preserved. Repeated spaces and tabs between words are reduced
    to one space, and trailing whitespace is removed.
    """
    line = line.rstrip(" \t")
    content = line.lstrip(" \t")
    indentation = line[: len(line) - len(content)]
    return indentation + _HORIZONTAL_WHITESPACE.sub(" ", content)


def normalize_text(text: str) -> str:
    """Normalize extracted text without losing paragraphs or punctuation.

    Rules:

    - ``\\r\\n`` and lone ``\\r`` become ``\\n``.
    - Disallowed control characters are removed.
    - Trailing whitespace is removed from every line.
    - Runs of spaces and tabs between words collapse to one space, while
      leading indentation is preserved.
    - Fenced Markdown code blocks (```` ``` ```` or ``~~~``) keep their internal
      whitespace so code is not reflowed.
    - Runs of blank lines collapse to a single blank line, preserving paragraph
      boundaries.
    - Leading and trailing whitespace is stripped from the result.

    The function is pure and never raises for string input; text containing only
    whitespace or control characters normalizes to ``""``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _remove_disallowed_controls(text)

    normalized_lines: list[str] = []
    in_fence = False
    for line in text.split("\n"):
        if _is_fence(line):
            normalized_lines.append(line.rstrip(" \t"))
            in_fence = not in_fence
            continue

        if in_fence:
            normalized_lines.append(line.rstrip(" \t"))
        else:
            normalized_lines.append(_collapse_line(line))

    # Collapse blank-line runs outside fenced blocks. Inside a fence, blank
    # lines can be significant, so they are left untouched.
    reduced_lines: list[str] = []
    in_fence = False
    blank_pending = False
    for line in normalized_lines:
        if _is_fence(line):
            if blank_pending and reduced_lines and reduced_lines[-1] != "":
                reduced_lines.append("")
            blank_pending = False
            reduced_lines.append(line)
            in_fence = not in_fence
            continue

        if in_fence:
            reduced_lines.append(line)
            continue

        if line == "":
            blank_pending = True
            continue

        if blank_pending and reduced_lines and reduced_lines[-1] != "":
            reduced_lines.append("")
        blank_pending = False
        reduced_lines.append(line)

    return "\n".join(reduced_lines).strip()
