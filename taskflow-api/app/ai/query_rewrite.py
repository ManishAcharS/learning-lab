"""Best-effort follow-up question rewriting for grounded retrieval.

The rewriter turns a conversational follow-up such as "What about the second
one?" into a standalone retrieval query using the existing configured
``AIService`` provider client. It is intentionally conservative:

* with no prior history it returns the original question without a provider
  call;
* history and input are screened with the existing guardrails before use;
* the rewritten query is bounded and guardrail-checked;
* any rewrite failure or timeout falls back to the original question.

Rewriting only affects retrieval. The final answer is always generated from
the user's original question and the retrieved document chunks.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from app.ai.prompting import (
    MAX_CONVERSATION_TURNS,
    ConversationTurn,
    InvalidPromptInput,
)
from app.services.guardrails import GuardrailStatus, evaluate_input
from observability import get_logger

logger = get_logger()

MAX_REWRITTEN_QUERY_LENGTH = 2000


class QueryRewriter(Protocol):
    """Minimal service surface needed to rewrite one follow-up question."""

    async def rewrite_query(
        self,
        question: str,
        history: Sequence[ConversationTurn],
    ) -> str: ...


def _safe_history(
    history: Sequence[ConversationTurn],
) -> list[ConversationTurn]:
    """Keep at most four recent complete turns that pass input guardrails."""
    safe: list[ConversationTurn] = []
    for turn in list(history)[-MAX_CONVERSATION_TURNS:]:
        user = getattr(turn, "user", None)
        assistant = getattr(turn, "assistant", None)
        if not isinstance(user, str) or not isinstance(assistant, str):
            continue
        user = user.strip()
        assistant = assistant.strip()
        if not user or not assistant:
            continue
        if evaluate_input(user).status is GuardrailStatus.REJECTED:
            continue
        if evaluate_input(assistant).status is GuardrailStatus.REJECTED:
            continue
        safe.append(ConversationTurn(user=user, assistant=assistant))
    return safe


async def rewrite_standalone_query(
    question: str,
    history: Sequence[ConversationTurn],
    ai_service: QueryRewriter,
) -> str:
    """Return a standalone retrieval query, falling back to ``question``.

    ``question`` is expected to have passed the route's input guardrail. The
    returned query is always a non-empty string no longer than
    :data:`MAX_REWRITTEN_QUERY_LENGTH`.
    """
    if not isinstance(question, str):
        raise InvalidPromptInput("question must be a string")
    original = question.strip()
    if not original:
        raise InvalidPromptInput("question must not be empty or whitespace-only")

    safe_history = _safe_history(history)
    if not safe_history:
        return original

    try:
        rewritten = await ai_service.rewrite_query(original, safe_history)
    except Exception:
        # Rewriting is best-effort. Do not leak provider details or content;
        # retrieval proceeds with the already-guardrailed original question.
        logger.warning(
            "query_rewrite.failed outcome=fallback",
            extra={"query_rewrite_outcome": "fallback"},
        )
        return original

    if not isinstance(rewritten, str):
        return original
    candidate = rewritten.strip().strip("\"'").strip()
    if not candidate or len(candidate) > MAX_REWRITTEN_QUERY_LENGTH:
        return original
    guard = evaluate_input(candidate)
    if guard.status is GuardrailStatus.REJECTED:
        return original
    return guard.text


__all__ = [
    "MAX_REWRITTEN_QUERY_LENGTH",
    "QueryRewriter",
    "rewrite_standalone_query",
]
