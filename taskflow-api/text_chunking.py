"""Deterministic, boundary-aware chunking for normalized document text.

Chunking is deliberately separate from extraction and normalization. It accepts
already-normalized text plus a document identifier, and returns immutable chunks
that carry the identifier and a zero-based sequential index.

Sizes are measured in Unicode characters, not bytes. The splitter prefers
paragraph, sentence, newline, and whitespace boundaries before falling back to a
hard character boundary, and never exceeds the configured ``chunk_size``.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_OVERLAP = 100

# Ordered from strongest to weakest boundary. The second value is the number of
# characters to include so the next chunk starts after the separator.
_BOUNDARIES: tuple[tuple[str, int], ...] = (
    ("\n\n", 2),  # paragraph
    (". ", 2),  # sentence
    ("! ", 2),
    ("? ", 2),
    ("。", 1),  # CJK sentence punctuation
    ("！", 1),
    ("？", 1),
    (".\n", 2),
    ("!\n", 2),
    ("?\n", 2),
    ("\n", 1),
    ("\t", 1),
    (" ", 1),
)


@dataclass(frozen=True, slots=True)
class TextChunk:
    """One deterministic slice of a document's normalized text."""

    document_id: str
    chunk_index: int
    text: str


def _validate_configuration(chunk_size: int, overlap: int) -> None:
    """Reject invalid chunk sizing before doing any work."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise ValueError("chunk_size must be a positive integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if isinstance(overlap, bool) or not isinstance(overlap, int):
        raise ValueError("overlap must be a non-negative integer")
    if overlap < 0:
        raise ValueError("overlap must be a non-negative integer")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")


def _preferred_end(window: str, minimum: int) -> int | None:
    """Return the last strong boundary in the window at or after ``minimum``.

    ``window`` is the remaining slice that fits inside the chunk size limit, and
    ``minimum`` is the earliest split that still guarantees forward progress
    once overlap is applied.
    """
    for separator, include in _BOUNDARIES:
        position = window.rfind(separator)
        if position == -1:
            continue
        candidate = position + include
        if candidate >= minimum:
            return candidate
    return None


def chunk_text(
    text: str,
    document_id: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[TextChunk]:
    """Split normalized text into deterministic, optionally overlapping chunks.

    Args:
        text: Normalized document text. Empty or whitespace-only input returns
            an empty list.
        document_id: Identifier copied onto every returned chunk.
        chunk_size: Maximum number of Unicode characters per chunk. Must be a
            positive integer.
        overlap: Number of characters repeated from the previous chunk at the
            start of the next chunk. Must be non-negative and smaller than
            ``chunk_size``.

    Returns:
        Chunks with sequential zero-based ``chunk_index`` values. No chunk has
        empty or whitespace-only text, and every chunk is at most ``chunk_size``
        characters long.

    Raises:
        ValueError: ``chunk_size`` or ``overlap`` is invalid.
    """
    _validate_configuration(chunk_size, overlap)

    if not text.strip():
        return []

    chunks: list[TextChunk] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        maximum_end = min(start + chunk_size, text_length)

        if maximum_end == text_length:
            end = text_length
        else:
            # A split must leave at least overlap + 1 characters behind so the
            # next start (end - overlap) always moves forward.
            minimum_end = overlap + 1
            preferred = _preferred_end(
                text[start:maximum_end],
                minimum_end,
            )
            end = start + preferred if preferred is not None else maximum_end

        piece = text[start:end]
        if piece.strip():
            chunks.append(
                TextChunk(
                    document_id=document_id,
                    chunk_index=len(chunks),
                    text=piece,
                )
            )

        if end >= text_length:
            break
        start = end - overlap

    return chunks
