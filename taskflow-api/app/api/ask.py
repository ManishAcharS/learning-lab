"""``POST /ask``: authenticated, grounded question answering.

The route reuses the existing pipeline instead of introducing a second one:

1. :class:`~app.schemas.ask.AskRequest` validates the request shape.
2. :func:`~app.services.guardrails.evaluate_input` screens the question before
   any database, embedding, or provider work.
3. The authenticated user's owned document IDs are read from ``documents`` and
   passed to :func:`~app.ai.retrieval.retrieve`, whose SQL also enforces
   ``documents.user_id``. No client-supplied identity or document IDs are used.
4. :meth:`ai_service.AIService.ask_grounded` builds the versioned ``answer_v1``
   prompt with the existing token-budget logic and calls the existing provider
   with its configured timeout.
5. Inline citations ``[n]`` and ``source_refs`` are resolved strictly against
   the chunks that the prompt builder actually included. Only those real chunks
   can become response sources; fabricated references are ignored, and an answer
   with no valid supporting citation becomes the exact refusal.

Errors use the application's safe ``{"detail": ...}`` mapping and never include
provider output, API keys, internal prompts, or stack traces.
"""

from __future__ import annotations

import re
import time
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select

from ai_service import AIService, AIServiceError, GroundedAnswer, get_ai_service
from app.ai.prompting import (
    PROMPT_VERSION,
    InvalidPromptInput,
    PromptTemplateError,
)
from app.ai.retrieval import (
    InvalidRetrievalInput,
    RetrievalError,
    retrieve,
)
from app.schemas.ask import AskRequest, AskResponse, AskSource
from app.services.guardrails import GuardrailStatus, evaluate_input
from deps import DbSession, get_current_active_user
from embedding_service import (
    EmbeddingService,
    EmbeddingServiceError,
    get_embedding_service,
)
from models import Document, User

router = APIRouter()

CurrentUser = Annotated[User, Depends(get_current_active_user)]

TOP_K = 5
REFUSAL = "I don't know based on the documents"

# The prompt numbers included chunks contiguously as [1], [2], ...
_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def _is_refusal(answer: str) -> bool:
    """Whether the model's answer is the grounded refusal (with punctuation)."""
    normalized = answer.strip().rstrip(".!").strip().casefold()
    return normalized == REFUSAL.casefold() or normalized.startswith(
        REFUSAL.casefold()
    )


def _resolve_grounded_answer(
    grounded: GroundedAnswer,
) -> tuple[str, list[AskSource]]:
    """Validate citations against included chunks and build safe sources.

    ``included_chunks`` is the exact ordered tuple numbered by the prompt, so
    ``[n]`` maps to ``included_chunks[n - 1]``. Citation numbers outside that
    range, or fabricated document references, cannot create a source. Invalid
    inline citation markers are removed from the returned answer. An answer
    with no valid citation is treated as an ungrounded refusal.
    """
    chunks = grounded.included_chunks
    answer_text = grounded.answer.answer.strip()
    if _is_refusal(answer_text):
        return REFUSAL, []

    def _citation_number(match: re.Match[str]) -> int:
        return int(match.group(1))

    cited_numbers: list[int] = [
        _citation_number(match)
        for match in _CITATION_PATTERN.finditer(answer_text)
    ]
    for reference in grounded.answer.source_refs:
        cited_numbers.extend(
            _citation_number(match)
            for match in _CITATION_PATTERN.finditer(reference)
        )

    sources: list[AskSource] = []
    seen: set[tuple[str, int]] = set()
    valid_numbers: set[int] = set()
    for number in cited_numbers:
        if not 1 <= number <= len(chunks):
            continue
        chunk = chunks[number - 1]
        valid_numbers.add(number)
        key = (chunk.document_id, chunk.chunk_index)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            AskSource(
                document_id=chunk.document_id,
                chunk_index=chunk.chunk_index,
                snippet=chunk.text.strip(),
            )
        )

    if not sources:
        return REFUSAL, []

    # Remove out-of-range [n] markers so the answer never displays a citation
    # that has no supporting retrieved source.
    cleaned_answer = _CITATION_PATTERN.sub(
        lambda match: (
            match.group(0)
            if int(match.group(1)) in valid_numbers
            else ""
        ),
        answer_text,
    ).strip()
    return cleaned_answer, sources


ASK_UNAUTHORIZED_RESPONSE = {
    "description": "Missing, invalid, expired, or user-less Bearer token.",
    "content": {
        "application/json": {
            "example": {"detail": "Could not validate credentials"},
        }
    },
}
ASK_VALIDATION_RESPONSE = {
    "description": "The question failed validation or an input guardrail.",
}
ASK_RETRIEVAL_UNAVAILABLE_RESPONSE = {
    "description": (
        "The configured database is not PostgreSQL with pgvector. Similarity "
        "search does not run on SQLite."
    ),
    "content": {
        "application/json": {
            "example": {
                "detail": "Similarity search requires PostgreSQL with pgvector"
            },
        }
    },
}


@router.post(
    "/ask",
    response_model=AskResponse,
    status_code=status.HTTP_200_OK,
    tags=["Ask"],
    summary="Answer an authenticated question from owned document chunks",
    description=(
        "Screens the question with the existing guardrails, retrieves the top "
        "five chunks from documents owned by the authenticated user through "
        "the existing pgvector retrieval, builds the versioned answer_v1 "
        "grounded prompt, and calls the existing AI provider with its "
        "configured timeout. Only retrieved chunks actually cited by the "
        "validated answer are returned as sources; fabricated citations are "
        "rejected and an answer without a valid supporting source becomes the "
        "exact refusal with empty sources. Authentication is required so "
        "anonymous callers cannot spend provider credits."
    ),
    response_description=(
        "The grounded answer, validated retrieved sources, prompt version, "
        "and end-to-end latency."
    ),
    responses={
        401: ASK_UNAUTHORIZED_RESPONSE,
        422: ASK_VALIDATION_RESPONSE,
        429: {
            "description": "The AI provider rate limit was reached.",
            "content": {
                "application/json": {
                    "example": {"detail": "AI service rate limit exceeded"},
                }
            },
        },
        500: {
            "description": "The question embedding or grounded prompt failed.",
        },
        502: {
            "description": "The embedding or AI provider failed safely.",
            "content": {
                "application/json": {
                    "example": {"detail": "AI service unavailable"},
                }
            },
        },
        503: ASK_RETRIEVAL_UNAVAILABLE_RESPONSE,
        504: {
            "description": "The AI provider did not answer within its timeout.",
            "content": {
                "application/json": {
                    "example": {"detail": "AI service timed out"},
                }
            },
        },
    },
)
async def ask_question(
    payload: AskRequest,
    db: DbSession,
    current_user: CurrentUser,
    embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service)],
    ai_service: Annotated[AIService, Depends(get_ai_service)],
) -> AskResponse:
    """Retrieve owned chunks and answer strictly from that cited context."""
    started_at = time.perf_counter()

    guard = evaluate_input(payload.question)
    if guard.status is GuardrailStatus.REJECTED:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=guard.reason,
        )
    question = guard.text

    # Ownership comes only from the verified JWT subject. Passing the owned
    # document IDs is an extra restriction; retrieve() also filters the SQL on
    # documents.user_id before ordering and limiting.
    owned_document_ids = list(
        db.scalars(
            select(Document.id).where(Document.user_id == current_user.id)
        ).all()
    )

    try:
        chunks = await retrieve(
            question,
            owned_document_ids,
            k=TOP_K,
            user_id=current_user.id,
            db=db,
            embedding_service=embedding_service,
        )
    except InvalidRetrievalInput as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from None
    except (EmbeddingServiceError, RetrievalError) as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.public_detail,
        ) from None

    def _latency_ms() -> int:
        return max(0, int(round((time.perf_counter() - started_at) * 1000)))

    # No matching owned context: refuse without an unnecessary provider call.
    if not chunks:
        return AskResponse(
            answer=REFUSAL,
            sources=[],
            prompt_version=PROMPT_VERSION,
            latency_ms=_latency_ms(),
        )

    try:
        grounded = await ai_service.ask_grounded(question, chunks)
    except InvalidPromptInput as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from None
    except PromptTemplateError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Answer prompt is unavailable",
        ) from None
    except AIServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.public_detail,
        ) from None

    answer, sources = _resolve_grounded_answer(grounded)
    return AskResponse(
        answer=answer,
        sources=sources,
        prompt_version=grounded.prompt_version,
        latency_ms=_latency_ms(),
    )
