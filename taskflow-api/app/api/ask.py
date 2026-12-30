"""``POST /ask``: authenticated, grounded question answering.

The route reuses the existing pipeline instead of introducing a second one:

1. :class:`~app.schemas.ask.AskRequest` validates the request shape.
2. :func:`~app.services.guardrails.evaluate_input` screens the question before
   any database, embedding, or provider work.
3. The authenticated user's owned document IDs are read from ``documents`` and
   passed to :func:`~app.ai.retrieval.retrieve`, whose SQL also enforces
   ``documents.user_id``. No client-supplied identity or document IDs are used.
4. :meth:`ai_service.AIService.ask_grounded` builds the versioned ``answer_v2``
   prompt with the existing token-budget logic and calls the existing provider
   with its configured timeout, and validates the response against protected
   prompt text and configured secret/canary values before returning it.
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
from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ai_service import AIService, AIServiceError, GroundedAnswer, get_ai_service
from app.ai.prompting import (
    MAX_CONVERSATION_TURNS,
    PROMPT_VERSION,
    ConversationTurn,
    InvalidPromptInput,
    PromptTemplateError,
    clip_history_message,
)
from app.ai.query_rewrite import rewrite_standalone_query
from app.ai.quota import (
    DAILY_ASK_LIMIT,
    consume_daily_quota,
    daily_quota_exceeded_content,
)
from app.ai.retrieval import (
    InvalidRetrievalInput,
    RetrievalError,
    existing_owned_document_ids,
    retrieve,
)
from app.ai.safety import SAFE_RESPONSE_DETAIL, validate_response
from app.ai.usage import LLMCallMetrics, record_llm_call
from app.schemas.ask import AskRequest, AskResponse, AskSource
from app.services.guardrails import (
    GuardrailStatus,
    evaluate_input,
)
from deps import DbSession, get_current_active_user
from embedding_service import (
    EmbeddingService,
    EmbeddingServiceError,
    get_embedding_service,
)
from models import Conversation, Document, Message, User
from observability import get_logger
from rate_limit import limiter

logger = get_logger()
router = APIRouter()

CurrentUser = Annotated[User, Depends(get_current_active_user)]

TOP_K = 5
REFUSAL = "I don't know based on the documents"
# Bounded scan so a malformed or very long thread can never load an unlimited
# number of rows; normal threads persist complete user/assistant pairs.
HISTORY_SCAN_LIMIT = 32
CONVERSATION_NOT_FOUND_DETAIL = "Conversation not found"
CONVERSATION_SAVE_FAILED_DETAIL = "Conversation could not be saved"

# The prompt numbers included chunks contiguously as [1], [2], ...
_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def _record_llm_call_safely(
    db: Session,
    *,
    user_id: int,
    metrics: LLMCallMetrics | None,
) -> None:
    """Persist one usage row without ever failing the successful AI response.

    Only safe metadata (outcome and exception type) is logged; prompts,
    answers, and provider payloads are never logged here.
    """
    if metrics is None:
        return
    try:
        record_llm_call(db, user_id=user_id, metrics=metrics)
    except Exception as exc:
        try:
            db.rollback()
        except Exception:
            pass
        logger.warning(
            "llm_usage.tracking_failed outcome=skipped error_type=%s",
            type(exc).__name__,
            extra={"usage_tracking_outcome": "skipped"},
        )


def _is_refusal(answer: str) -> bool:
    """Whether the model's answer is the grounded refusal (with punctuation)."""
    normalized = answer.strip().rstrip(".!").strip().casefold()
    return normalized == REFUSAL.casefold() or normalized.startswith(
        REFUSAL.casefold()
    )


def _resolve_grounded_answer(
    grounded: GroundedAnswer,
    *,
    existing_document_ids: set[str] | None = None,
) -> tuple[str, list[AskSource]]:
    """Validate citations against included chunks and build safe sources.

    ``included_chunks`` is the exact ordered tuple numbered by the prompt, so
    ``[n]`` maps to ``included_chunks[n - 1]``. Citation numbers outside that
    range, or fabricated document references, cannot create a source. When
    ``existing_document_ids`` is supplied, chunks whose document was deleted
    concurrently are excluded too. Invalid inline citation markers are removed
    from the returned answer. An answer with no valid citation is treated as an
    ungrounded refusal.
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
        if (
            existing_document_ids is not None
            and chunk.document_id not in existing_document_ids
        ):
            continue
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


def _load_recent_turns(
    db: Session,
    conversation_id: int,
) -> list[ConversationTurn]:
    """Load at most four complete, guardrail-safe prior turns in order.

    Messages are read newest-first with a hard scan bound, reversed into
    chronological order, and paired as complete user/assistant turns. Trailing
    or malformed unpaired messages are ignored. Each stored message is treated
    as untrusted content; a turn containing a high-confidence injection attempt
    is excluded from both rewriting and the answer prompt.
    """
    rows = db.scalars(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.id.desc())
        .limit(HISTORY_SCAN_LIMIT)
    ).all()
    rows.reverse()

    turns: list[ConversationTurn] = []
    pending_user: str | None = None
    for row in rows:
        if row.role == "user":
            pending_user = clip_history_message(row.content)
        elif row.role == "assistant" and pending_user is not None:
            assistant = clip_history_message(row.content)
            if (
                evaluate_input(pending_user).status is not GuardrailStatus.REJECTED
                and evaluate_input(assistant).status
                is not GuardrailStatus.REJECTED
            ):
                turns.append(
                    ConversationTurn(
                        user=pending_user,
                        assistant=assistant,
                    )
                )
            pending_user = None
    return turns[-MAX_CONVERSATION_TURNS:]


def _persist_turn(
    db: Session,
    conversation: Conversation | None,
    *,
    user_id: int,
    question: str,
    answer: str,
) -> int:
    """Atomically save one complete user/assistant turn.

    A new conversation and both messages are committed together only after the
    answer has been produced. Any database failure rolls back the whole write,
    so callers never observe an empty conversation or a user message without
    its matching assistant response.
    """
    try:
        if conversation is None:
            conversation = Conversation(user_id=user_id)
            db.add(conversation)
            db.flush()
        else:
            conversation.updated_at = datetime.now(timezone.utc)
        db.add_all(
            [
                Message(
                    conversation_id=conversation.id,
                    role="user",
                    content=question,
                ),
                Message(
                    conversation_id=conversation.id,
                    role="assistant",
                    content=answer,
                ),
            ]
        )
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=CONVERSATION_SAVE_FAILED_DETAIL,
        ) from None
    return conversation.id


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
        "Screens the question with the existing guardrails, optionally loads "
        "the most recent four complete turns of an owned conversation, rewrites "
        "follow-ups into a standalone retrieval query when history exists, "
        "retrieves the top five chunks from documents owned by the "
        "authenticated user through the existing pgvector retrieval, builds the "
        "versioned answer_v2 grounded prompt with isolated untrusted "
        "conversation context, and calls the existing AI provider with its "
        "configured timeout. Only retrieved chunks actually cited by the "
        "validated answer are returned as sources; fabricated citations are "
        "rejected and an answer without a valid supporting source becomes the "
        "exact refusal with empty sources. Conversation ID is optional; omit it "
        "to start a new conversation. Another user's or a nonexistent "
        "conversation returns 404. Both the question and final answer are "
        "persisted together only after generation succeeds. Authenticated "
        "requests are limited to 10 per minute by the shared SlowAPI limiter "
        "and to 50 per UTC calendar day per user; quota is consumed once a "
        "request passes authentication and input guardrails, so later "
        "provider failures still count toward the daily limit."
    ),
    response_description=(
        "The grounded answer, validated retrieved sources, prompt version, "
        "and end-to-end latency."
    ),
    responses={
        401: ASK_UNAUTHORIZED_RESPONSE,
        404: {
            "description": (
                "The requested conversation does not exist or belongs to "
                "another user."
            ),
            "content": {
                "application/json": {
                    "example": {"detail": CONVERSATION_NOT_FOUND_DETAIL},
                }
            },
        },
        422: ASK_VALIDATION_RESPONSE,
        429: {
            "description": (
                "The per-minute request limit, the user's daily quota, or the "
                "AI provider rate limit was reached."
            ),
            "content": {
                "application/json": {
                    "examples": {
                        "burst_limit": {
                            "value": {"detail": "Rate limit exceeded"},
                        },
                        "daily_quota": {
                            "value": {
                                "detail": "Daily ask quota exceeded",
                                "limit": DAILY_ASK_LIMIT,
                                "used": DAILY_ASK_LIMIT,
                                "reset_at": "2026-12-29T00:00:00+00:00",
                            },
                        },
                        "provider_limit": {
                            "value": {
                                "detail": "AI service rate limit exceeded",
                            },
                        },
                    },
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
@limiter.limit("10/minute")
async def ask_question(
    request: Request,
    response: Response,
    payload: AskRequest,
    db: DbSession,
    current_user: CurrentUser,
    embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service)],
    ai_service: Annotated[AIService, Depends(get_ai_service)],
) -> AskResponse | JSONResponse:
    """Retrieve owned chunks and answer strictly from that cited context."""
    started_at = time.perf_counter()

    guard = evaluate_input(payload.question)
    if guard.status is GuardrailStatus.REJECTED:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=guard.reason,
        )
    question = guard.text

    # Count this admitted request before any retrieval or LLM work. The
    # increment is atomic and committed immediately, so failed provider calls
    # still consume quota and concurrent requests cannot exceed the daily cap.
    quota = consume_daily_quota(db, user_id=current_user.id)
    if not quota.allowed:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content=daily_quota_exceeded_content(quota),
        )

    # Conversation ownership is verified from the verified JWT subject and the
    # conversation's stored user_id. Nonexistent and foreign conversations are
    # indistinguishable 404 responses.
    conversation: Conversation | None = None
    history_turns: list[ConversationTurn] = []
    if payload.conversation_id is not None:
        conversation = db.scalar(
            select(Conversation).where(
                Conversation.id == payload.conversation_id,
                Conversation.user_id == current_user.id,
            )
        )
        if conversation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=CONVERSATION_NOT_FOUND_DETAIL,
            )
        history_turns = _load_recent_turns(db, conversation.id)

    # Ownership comes only from the verified JWT subject. Passing the owned
    # document IDs is an extra restriction; retrieve() also filters the SQL on
    # documents.user_id before ordering and limiting.
    owned_document_ids = list(
        db.scalars(
            select(Document.id).where(Document.user_id == current_user.id)
        ).all()
    )

    # No owned documents: refuse without query rewriting, retrieval, embedding,
    # or an LLM call. This is distinct from owned documents whose retrieval
    # returns no relevant chunks, handled below.
    prompt_version = PROMPT_VERSION
    if not owned_document_ids:
        answer_text = REFUSAL
        sources: list[AskSource] = []
    else:
        # Resolve conversational references before retrieval. The final answer
        # is still generated from the original question and separate document
        # evidence.
        rewrite_metrics: list[LLMCallMetrics] = []
        retrieval_question = await rewrite_standalone_query(
            question,
            history_turns,
            ai_service,
            on_metrics=rewrite_metrics.append,
        )
        for metrics in rewrite_metrics:
            _record_llm_call_safely(
                db,
                user_id=current_user.id,
                metrics=metrics,
            )

        try:
            chunks = await retrieve(
                retrieval_question,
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

        if not chunks:
            # Owned documents exist but no relevant chunks matched: refuse
            # without an unnecessary answer call.
            answer_text = REFUSAL
            sources = []
        else:
            answer_started_at = time.perf_counter()
            try:
                if history_turns:
                    grounded = await ai_service.ask_grounded(
                        question,
                        chunks,
                        history=history_turns,
                    )
                else:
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

            metrics = getattr(grounded, "metrics", None)
            if not isinstance(metrics, LLMCallMetrics):
                metrics = LLMCallMetrics(
                    model_name=getattr(ai_service, "model", None) or "unknown",
                    latency_ms=max(
                        0,
                        int(
                            round(
                                (time.perf_counter() - answer_started_at) * 1000
                            )
                        ),
                    ),
                )
            _record_llm_call_safely(
                db,
                user_id=current_user.id,
                metrics=metrics,
            )

            safety_result = validate_response(
                "\n".join(
                    (
                        grounded.answer.answer,
                        grounded.answer.uncertainty,
                    )
                ),
                protected_texts=(
                    (grounded.system_instruction,)
                    if grounded.system_instruction
                    else ()
                ),
            )
            if safety_result.blocked:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=SAFE_RESPONSE_DETAIL,
                )

            # Re-check ownership/existence after the LLM call so a document
            # deleted concurrently cannot appear in citations.
            current_document_ids = existing_owned_document_ids(
                db,
                user_id=current_user.id,
                document_ids=[
                    chunk.document_id for chunk in grounded.included_chunks
                ],
            )
            answer_text, sources = _resolve_grounded_answer(
                grounded,
                existing_document_ids=current_document_ids,
            )
            prompt_version = grounded.prompt_version

    def _latency_ms() -> int:
        return max(0, int(round((time.perf_counter() - started_at) * 1000)))

    conversation_id = _persist_turn(
        db,
        conversation,
        user_id=current_user.id,
        question=question,
        answer=answer_text,
    )
    return AskResponse(
        conversation_id=conversation_id,
        answer=answer_text,
        sources=sources,
        prompt_version=prompt_version,
        latency_ms=_latency_ms(),
    )
