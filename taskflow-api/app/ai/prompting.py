"""Versioned grounded-answer prompt construction.

The prompt template lives in ``prompts/answer_v1.txt`` and is addressed by the
public :data:`PROMPT_VERSION` identifier. The template keeps trusted system
instructions separate from the untrusted context and question, so callers can
send the two sections through separate provider fields.

Token accounting
----------------
This project has no tokenizer dependency (``tiktoken``, ``tokenizers``,
``sentencepiece``, and model-specific loaders are all absent). Rather than
pretending character counts are exact provider tokens, :func:`estimate_tokens`
is a deterministic, documented approximation:

* each run of ASCII letters, digits, or underscores costs ``ceil(len / 4)``;
* each whitespace run costs ``ceil(len / 4)``;
* every other character (punctuation, symbols, non-ASCII characters) costs 1.

It intentionally over-counts punctuation and non-ASCII text so the budget is
conservative. Provider tokenization can still differ; the estimate is used
only to enforce a reproducible local context budget and is exposed on each
built prompt as ``context_tokens``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

PROMPT_VERSION = "answer_v1"
PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
DEFAULT_TOKEN_BUDGET = 2048

SYSTEM_START = "### SYSTEM INSTRUCTIONS ###"
SYSTEM_END = "### END SYSTEM INSTRUCTIONS ###"
USER_START = "### USER INPUT ###"
USER_END = "### END USER INPUT ###"

_PLACEHOLDER_PATTERN = re.compile(r"\{\{(context|question)\}\}")
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+|\s+|.", re.DOTALL)


class PromptError(Exception):
    """Base class for prompt construction failures."""


class InvalidPromptInput(PromptError, ValueError):
    """The question, chunks, or token budget is invalid."""


class PromptTemplateError(PromptError):
    """The versioned prompt template is missing or malformed."""


class SuppliedChunk(Protocol):
    """Any retrieved chunk carrying text; retrieval results satisfy this."""

    text: str


@dataclass(frozen=True, slots=True)
class GroundedPrompt:
    """A rendered grounded prompt plus the chunks that fit the budget."""

    version: str
    system_instruction: str
    user_input: str
    text: str
    included_chunks: tuple[Any, ...]
    context_tokens: int
    token_budget: int


def estimate_tokens(text: str) -> int:
    """Return a deterministic, conservative estimate of text tokens.

    This is not the provider's exact tokenizer. ASCII word runs and whitespace
    runs are counted as ``ceil(length / 4)`` and every punctuation or non-ASCII
    character counts as one token. The same input always returns the same
    value, and punctuation/non-ASCII text is deliberately over-counted.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text:
        return 0
    total = 0
    for piece in _TOKEN_PATTERN.findall(text):
        first = piece[0]
        if first.isspace():
            total += max(1, math.ceil(len(piece) / 4))
        elif piece.isascii() and (first.isalnum() or first == "_"):
            total += max(1, math.ceil(len(piece) / 4))
        else:
            total += len(piece)
    return total


@lru_cache(maxsize=4)
def load_template(version: str = PROMPT_VERSION) -> str:
    """Load the versioned prompt template text from ``prompts/``."""
    if not isinstance(version, str) or not version.strip():
        raise InvalidPromptInput("prompt version must be a non-empty string")
    path = PROMPTS_DIR / f"{version}.txt"
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PromptTemplateError(
            f"prompt template {version!r} is unavailable"
        ) from exc


@lru_cache(maxsize=4)
def _template_sections(version: str) -> tuple[str, str]:
    """Split a template into system instruction and user-input templates."""
    raw = load_template(version)
    for marker in (SYSTEM_START, SYSTEM_END, USER_START, USER_END):
        if marker not in raw:
            raise PromptTemplateError(
                f"prompt template {version!r} is missing marker {marker!r}"
            )
    try:
        system = raw.split(SYSTEM_START, 1)[1].split(SYSTEM_END, 1)[0].strip()
        user_template = raw.split(USER_START, 1)[1].split(USER_END, 1)[0].strip()
    except IndexError as exc:
        raise PromptTemplateError(
            f"prompt template {version!r} has malformed sections"
        ) from exc
    if not system or not user_template:
        raise PromptTemplateError(
            f"prompt template {version!r} has an empty section"
        )
    if "{{context}}" not in user_template or "{{question}}" not in user_template:
        raise PromptTemplateError(
            f"prompt template {version!r} must contain context and question placeholders"
        )
    return system, user_template


def _render(template: str, *, context: str, question: str) -> str:
    """Fill placeholders in one pass so chunk text cannot expand placeholders."""
    replacements = {"context": context, "question": question}
    return _PLACEHOLDER_PATTERN.sub(
        lambda match: replacements[match.group(1)],
        template,
    )


def _validate_question(question: str) -> str:
    if not isinstance(question, str):
        raise InvalidPromptInput("question must be a string")
    trimmed = question.strip()
    if not trimmed:
        raise InvalidPromptInput("question must not be empty or whitespace-only")
    return trimmed


def _validate_token_budget(token_budget: int) -> int:
    if isinstance(token_budget, bool) or not isinstance(token_budget, int):
        raise InvalidPromptInput("token_budget must be a positive integer")
    if token_budget <= 0:
        raise InvalidPromptInput("token_budget must be a positive integer")
    return token_budget


def _normalize_chunks(chunks: Iterable[SuppliedChunk]) -> list[Any]:
    if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Iterable):
        raise InvalidPromptInput("chunks must be an iterable of chunk objects")
    normalized: list[Any] = []
    for position, chunk in enumerate(chunks):
        text = getattr(chunk, "text", None)
        if not isinstance(text, str):
            raise InvalidPromptInput(
                f"chunks[{position}].text must be a string"
            )
        stripped = text.strip()
        if not stripped:
            raise InvalidPromptInput(
                f"chunks[{position}].text must not be empty or whitespace-only"
            )
        normalized.append(chunk)
    return normalized


def format_context(chunks: Iterable[SuppliedChunk]) -> str:
    """Render chunks as contiguous ``[1]``, ``[2]``, ... context entries."""
    entries = [
        f"[{number}]\n{chunk.text.strip()}"
        for number, chunk in enumerate(chunks, start=1)
    ]
    return "\n\n".join(entries)


def _select_chunks(
    chunks: list[Any],
    token_budget: int,
) -> tuple[list[Any], str, int]:
    """Include whole chunks in order while the context stays within budget."""
    included: list[Any] = []
    context = ""
    for chunk in chunks:
        candidate = included + [chunk]
        candidate_context = format_context(candidate)
        candidate_tokens = estimate_tokens(candidate_context)
        if candidate_tokens <= token_budget:
            included = candidate
            context = candidate_context
    return included, context, estimate_tokens(context)


def build_grounded_prompt(
    question: str,
    chunks: Iterable[SuppliedChunk],
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    *,
    version: str = PROMPT_VERSION,
) -> GroundedPrompt:
    """Build the versioned grounded prompt from retrieved chunks.

    ``token_budget`` bounds the estimated token count of the numbered CONTEXT
    block only; the fixed system instructions and the question are outside that
    budget. Chunks are considered in retrieval order and included whole (never
    truncated) when the resulting context stays within the budget. Included
    chunks are numbered contiguously from ``[1]``.
    """
    trimmed_question = _validate_question(question)
    budget = _validate_token_budget(token_budget)
    normalized_chunks = _normalize_chunks(chunks)
    system_instruction, user_template = _template_sections(version)

    included, context, context_tokens = _select_chunks(
        normalized_chunks,
        budget,
    )
    rendered_context = context if context else "(no context chunks supplied)"
    user_input = _render(
        user_template,
        context=rendered_context,
        question=trimmed_question,
    )
    text = (
        "SYSTEM INSTRUCTIONS:\n"
        f"{system_instruction}\n\n"
        "USER INPUT:\n"
        f"{user_input}"
    )
    return GroundedPrompt(
        version=version,
        system_instruction=system_instruction,
        user_input=user_input,
        text=text,
        included_chunks=tuple(included),
        context_tokens=context_tokens,
        token_budget=budget,
    )


def build_prompt(
    question: str,
    chunks: Iterable[SuppliedChunk],
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    *,
    version: str = PROMPT_VERSION,
) -> str:
    """Return the fully rendered grounded prompt text for ``version``."""
    return build_grounded_prompt(
        question,
        chunks,
        token_budget,
        version=version,
    ).text
