"""Deterministic sanitization for untrusted ``/ask`` questions.

Design
------
Sanitization is narrow and deterministic: it only normalizes line endings,
removes malformed control characters, and trims surrounding whitespace. It
never rewrites wording, collapses internal spaces, interprets SQL-like text,
or logs the input. Ordinary Unicode text, combining marks, emoji, and valid
multilingual characters are preserved exactly.

Removed characters
------------------
* C0 controls U+0000-U+0008 and U+000B-U+001F, including NUL (U+0000).
* DEL (U+007F) and C1 controls U+0080-U+009F.
* Unpaired UTF-16 surrogates U+D800-U+DFFF, which are not valid Unicode
  scalar values and cannot be encoded safely downstream.

Normalized or preserved characters
----------------------------------
* CRLF and CR line endings are normalized to LF (U+000A).
* Horizontal tab (U+0009) and LF (U+000A) are preserved.
* All other Unicode characters, including emoji and valid multilingual text,
  are preserved as-is.
* Leading and trailing whitespace is removed with ``str.strip()``; internal
  whitespace is preserved.
"""

from __future__ import annotations

import re

# Removed: C0 controls except tab (U+0009) and LF (U+000A), DEL, C1 controls,
# and unpaired UTF-16 surrogates. CR is normalized to LF before removal.
_DISALLOWED_CONTROL = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]"
)


def sanitize_question(text: str) -> str:
    """Return deterministic, non-destructive sanitized question text.

    Raises:
        TypeError: If ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _DISALLOWED_CONTROL.sub("", normalized)
    return cleaned.strip()


__all__ = ["sanitize_question"]
