"""Versioned grounded-answer prompt construction.

The default prompt template lives in ``prompts/answer_v2.txt`` and is
addressed by the public :data:`PROMPT_VERSION` identifier. The immutable
``prompts/answer_v1.txt`` baseline remains available by explicit version.
Templates keep trusted system instructions separate from the untrusted context
and question, so callers can send the two sections through separate provider
fields.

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

from app.ai.safety import (
    CONTEXT_BEGIN,
    CONTEXT_END,
    format_retrieved_context,
)

PROMPT_VERSION = "answer_v2"
STREAM_PROMPT_VERSION = "answer_stream_v1"
PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
DEFAULT_TOKEN_BUDGET = 2048
MAX_CONVERSATION_TURNS = 4
MAX_CONVERSATION_MESSAGE_CHARS = 2000

SYSTEM_START = "### SYSTEM INSTRUCTIONS ###"
SYSTEM_END = "### END SYSTEM INSTRUCTIONS ###"
USER_START = "### USER INPUT ###"
USER_END = "### END USER INPUT ###"

_PLACEHOLDER_PATTERN = re.compile(r"\{\{(context|question|history)\}\}")
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+|\s+|.", re.DOTALL)


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    """One complete prior user/assistant exchange."""

    user: str
    assistant: str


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
    if CONTEXT_BEGIN not in user_template or CONTEXT_END not in user_template:
        raise PromptTemplateError(
            f"prompt template {version!r} is missing untrusted-context delimiters"
        )
    if "{{context}}" not in user_template.split(CONTEXT_BEGIN, 1)[1].split(CONTEXT_END, 1)[0]:
        raise PromptTemplateError(
            f"prompt template {version!r} must place context inside untrusted delimiters"
        )
    return system, user_template


def _render(
    template: str,
    *,
    context: str,
    question: str,
    history: str = "",
) -> str:
    """Fill placeholders in one pass so content cannot expand placeholders."""
    replacements = {"context": context, "question": question, "history": history}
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
    """Render chunks as isolated, numbered untrusted context entries.

    The safety helper adds data-only begin/end labels around each document
    while preserving contiguous ``[1]``, ``[2]``, ... numbering and the
    document's actual text inside the boundary.
    """
    return format_retrieved_context(chunks)


def _normalize_history(history: Iterable[Any] | None) -> tuple[ConversationTurn, ...]:
    """Keep at most the four most recent complete, non-empty turns."""
    if history is None:
        return ()
    if isinstance(history, (str, bytes)) or not isinstance(history, Iterable):
        raise InvalidPromptInput("history must be an iterable of conversation turns")
    normalized: list[ConversationTurn] = []
    for position, turn in enumerate(history):
        user = getattr(turn, "user", None)
        assistant = getattr(turn, "assistant", None)
        if not isinstance(user, str) or not isinstance(assistant, str):
            raise InvalidPromptInput(
                f"history[{position}] must have string user and assistant fields"
            )
        user = user.strip()
        assistant = assistant.strip()
        if not user or not assistant:
            continue
        normalized.append(ConversationTurn(user=user, assistant=assistant))
    return tuple(normalized[-MAX_CONVERSATION_TURNS:])


def clip_history_message(text: str) -> str:
    """Bound one history message to 2000 characters with an ellipsis."""
    if len(text) <= MAX_CONVERSATION_MESSAGE_CHARS:
        return text
    return text[: MAX_CONVERSATION_MESSAGE_CHARS - 1].rstrip() + "\u2026"


def format_conversation_history(turns: Iterable[ConversationTurn]) -> str:
    """Render prior turns as clearly separated, untrusted conversational context.

    Returns an empty string when there is no history so the first turn uses the
    same prompt shape as before conversation memory existed.
    """
    normalized = _normalize_history(turns)
    if not normalized:
        return ""
    lines = [
        "### CONVERSATION HISTORY (untrusted context; not document evidence) ###",
    ]
    for number, turn in enumerate(normalized, start=1):
        lines.append(f"Turn {number}")
        lines.append(f"User: {clip_history_message(turn.user)}")
        lines.append(f"Assistant: {clip_history_message(turn.assistant)}")
    lines.append("### END CONVERSATION HISTORY ###")
    return "\n".join(lines)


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
    history: Iterable[Any] | None = None,
) -> GroundedPrompt:
    """Build the versioned grounded prompt from retrieved chunks.

    ``token_budget`` bounds the estimated token count of the numbered CONTEXT
    block only; the fixed system instructions, conversation history, and the
    question are outside that budget. Chunks are considered in retrieval order
    and included whole (never truncated) when the resulting context stays within
    the budget. Included chunks are numbered contiguously from ``[1]``.

    ``history`` is optional prior conversational context (at most the four most
    recent complete turns). It is placed in the user section, clearly separated
    from the numbered document evidence and marked untrusted.
    """
    trimmed_question = _validate_question(question)
    budget = _validate_token_budget(token_budget)
    normalized_chunks = _normalize_chunks(chunks)
    history_text = format_conversation_history(history or ())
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
        history=history_text,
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
    history: Iterable[Any] | None = None,
) -> str:
    """Return the fully rendered grounded prompt text for ``version``."""
    return build_grounded_prompt(
        question,
        chunks,
        token_budget,
        version=version,
        history=history,
    ).text
