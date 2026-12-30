"""``POST /ask/stream``: server-sent-event grounded answers.

The endpoint reuses the existing ``POST /ask`` preparation pipeline: request
validation, input guardrails, conversation ownership and history, follow-up
query rewriting, owned-chunk retrieval, prompt construction, citation
resolution, safety validation, conversation persistence, and LLM usage
tracking. Only the final provider call is streamed token by token.

SSE event order is fixed: zero or more ``token`` events, one ``sources`` event,
then one ``done`` event. A mid-stream provider, safety, or persistence failure
emits one safe ``error`` event and closes cleanly without persisting the turn.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select

from ai_service import (
    AIService,
    AIServiceError,
    GroundedStream,
    get_ai_service,
)
from app.ai.prompting import (
    ConversationTurn,
    InvalidPromptInput,
    PromptTemplateError,
)
from app.ai.query_rewrite import rewrite_standalone_query
from app.ai.retrieval import (
    InvalidRetrievalInput,
    RetrievalError,
    existing_owned_document_ids,
    retrieve,
)
from app.ai.safety import SAFE_RESPONSE_DETAIL, validate_response
from app.ai.usage import LLMCallMetrics, record_llm_call
from app.api.ask import (
    CONVERSATION_NOT_FOUND_DETAIL,
    REFUSAL,
    TOP_K,
    _load_recent_turns,
    _persist_turn,
)
from app.schemas.ask import AskRequest, AskSource
from app.services.guardrails import GuardrailStatus, evaluate_input
from deps import DbSession, get_current_active_user
from embedding_service import (
    EmbeddingService,
    EmbeddingServiceError,
    get_embedding_service,
)
from models import Conversation, Document, User
from observability import get_logger

logger = get_logger()
router = APIRouter()

CurrentUser = Annotated[User, Depends(get_current_active_user)]

SSE_MEDIA_TYPE = "text/event-stream"
SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}


def _sse(event: str, data: dict[str, Any]) -> str:
    """Render one SSE frame with compact JSON data on a single line."""
    payload = json.dumps(
        data,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"event: {event}\ndata: {payload}\n\n"


def _record_llm_call_safely(
    db: Any,
    *,
    user_id: int,
    metrics: LLMCallMetrics | None,
) -> None:
    """Persist one usage row without ever failing an active stream."""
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


class _StreamingCitationFilter:
    """Drop fabricated inline citation markers before they are emitted.

    The filter holds back a trailing potential marker (``[`` followed by
    digits) so a marker split across provider deltas can still be validated
    as a unit. Valid ``[n]`` markers are emitted and recorded; out-of-range
    markers are removed before any client sees them.
    """

    def __init__(self, chunk_count: int) -> None:
        self._chunk_count = chunk_count
        self._buffer = ""
        self.cited_numbers: list[int] = []

    def feed(self, text: str) -> list[str]:
        """Consume one text delta and return safe text pieces to emit."""
        if not text:
            return []
        self._buffer += text
        pieces: list[str] = []
        while self._buffer:
            start = self._buffer.find("[")
            if start == -1:
                pieces.append(self._buffer)
                self._buffer = ""
                break
            if start > 0:
                pieces.append(self._buffer[:start])
                self._buffer = self._buffer[start:]

            end = self._buffer.find("]", 1)
            if end == -1:
                tail = self._buffer[1:]
                if (
                    tail == ""
                    or (
                        tail.isascii()
                        and tail.isdigit()
                        and len(tail) <= 10
                    )
                ):
                    break
                pieces.append("[")
                self._buffer = self._buffer[1:]
                continue

            content = self._buffer[1:end]
            if content and content.isascii() and content.isdigit():
                number = int(content)
                if 1 <= number <= self._chunk_count:
                    pieces.append(self._buffer[: end + 1])
                    self.cited_numbers.append(number)
                self._buffer = self._buffer[end + 1 :]
                continue

            pieces.append(self._buffer[: end + 1])
            self._buffer = self._buffer[end + 1 :]

        return [piece for piece in pieces if piece]

    def finish(self) -> str:
        """Drop an incomplete trailing bracket marker and flush safe text."""
        remaining = self._buffer
        self._buffer = ""
        if remaining.startswith("[") and all(
            char.isascii() and char.isdigit() for char in remaining[1:]
        ):
            return ""
        return remaining


def _sources_for_numbers(
    chunks: tuple[Any, ...],
    cited_numbers: list[int],
) -> list[AskSource]:
    """Build deduplicated sources only from chunks supplied to the model."""
    sources: list[AskSource] = []
    seen: set[tuple[str, int]] = set()
    for number in cited_numbers:
        if not 1 <= number <= len(chunks):
            continue
        chunk = chunks[number - 1]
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
    return sources


def _stream_metrics(
    stream_obj: GroundedStream,
    *,
    ai_service: AIService,
    started_at: float,
) -> LLMCallMetrics:
    """Return provider metrics, falling back to measured latency safely."""
    metrics = getattr(stream_obj, "metrics", None)
    if isinstance(metrics, LLMCallMetrics):
        return metrics
    return LLMCallMetrics(
        model_name=getattr(ai_service, "model", None) or "unknown",
        latency_ms=max(
            0,
            int(round((time.perf_counter() - started_at) * 1000)),
        ),
    )


async def _stream_refusal_response(
    db: Any,
    conversation: Conversation | None,
    *,
    user_id: int,
    question: str,
) -> AsyncIterator[str]:
    """Emit the grounded refusal through the same SSE event contract."""
    try:
        yield _sse("token", {"text": REFUSAL})
        try:
            _persist_turn(
                db,
                conversation,
                user_id=user_id,
                question=question,
                answer=REFUSAL,
            )
        except HTTPException as exc:
            yield _sse("error", {"detail": exc.detail})
            return
        yield _sse("sources", {"sources": []})
        yield _sse("done", {})
    except asyncio.CancelledError:
        raise
    except GeneratorExit:
        raise
    except HTTPException as exc:
        yield _sse("error", {"detail": exc.detail})
    except Exception as exc:
        logger.error(
            "ask.stream refused_path_failed error_type=%s",
            type(exc).__name__,
        )
        yield _sse("error", {"detail": "Internal server error"})


async def _close_stream_safely(stream_obj: Any) -> None:
    """Close a provider stream object without masking cancellation."""
    close = getattr(stream_obj, "aclose", None)
    if not callable(close):
        close = getattr(stream_obj, "close", None)
    if not callable(close):
        return
    try:
        result = close()
        if asyncio.iscoroutine(result) or hasattr(result, "__await__"):
            await result
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning(
            "ask.stream.close_failed error_type=%s",
            type(exc).__name__,
        )


async def _stream_grounded_response(
    stream_obj: Any,
    db: Any,
    conversation: Conversation | None,
    *,
    user_id: int,
    question: str,
    ai_service: AIService,
    started_at: float,
    retrieved_chunks: tuple[Any, ...] = (),
) -> AsyncIterator[str]:
    """Relay provider tokens, validate them, then persist and finish."""
    included_chunks = getattr(stream_obj, "included_chunks", None)
    chunks = tuple(
        retrieved_chunks if included_chunks is None else included_chunks
    )
    citation_filter = _StreamingCitationFilter(len(chunks))
    system_instruction = getattr(stream_obj, "system_instruction", "")
    protected_texts = (system_instruction,) if system_instruction else ()
    answer_text = ""

    try:
        async for token in stream_obj:
            for piece in citation_filter.feed(token):
                candidate = answer_text + piece
                if validate_response(
                    candidate,
                    protected_texts=protected_texts,
                ).blocked:
                    yield _sse("error", {"detail": SAFE_RESPONSE_DETAIL})
                    return
                answer_text = candidate
                yield _sse("token", {"text": piece})

        tail = citation_filter.finish()
        if tail:
            candidate = answer_text + tail
            if validate_response(
                candidate,
                protected_texts=protected_texts,
            ).blocked:
                yield _sse("error", {"detail": SAFE_RESPONSE_DETAIL})
                return
            answer_text = candidate
            yield _sse("token", {"text": tail})

        if not answer_text.strip():
            # Only fabricated markers (or whitespace) were supplied: mirror the
            # non-streaming refusal rather than sending an empty answer.
            answer_text = REFUSAL
            yield _sse("token", {"text": REFUSAL})

        metrics = _stream_metrics(
            stream_obj,
            ai_service=ai_service,
            started_at=started_at,
        )
        _record_llm_call_safely(
            db,
            user_id=user_id,
            metrics=metrics,
        )

        # Never emit a source whose document was deleted while the stream was
        # running; ownership is re-checked in the same query.
        current_document_ids = existing_owned_document_ids(
            db,
            user_id=user_id,
            document_ids=[chunk.document_id for chunk in chunks],
        )
        live_cited_numbers = [
            number
            for number in citation_filter.cited_numbers
            if 1 <= number <= len(chunks)
            and chunks[number - 1].document_id in current_document_ids
        ]
        sources = _sources_for_numbers(
            chunks,
            live_cited_numbers,
        )
        try:
            _persist_turn(
                db,
                conversation,
                user_id=user_id,
                question=question,
                answer=answer_text,
            )
        except HTTPException as exc:
            yield _sse("error", {"detail": exc.detail})
            return

        yield _sse(
            "sources",
            {
                "sources": [
                    source.model_dump(mode="json") for source in sources
                ]
            },
        )
        yield _sse("done", {})
    except asyncio.CancelledError:
        raise
    except GeneratorExit:
        raise
    except AIServiceError as exc:
        yield _sse("error", {"detail": exc.public_detail})
    except HTTPException as exc:
        yield _sse("error", {"detail": exc.detail})
    except Exception as exc:
        logger.error(
            "ask.stream failed error_type=%s",
            type(exc).__name__,
        )
        yield _sse("error", {"detail": "Internal server error"})
    finally:
        await _close_stream_safely(stream_obj)


def _streaming_response(events: AsyncIterator[str]) -> StreamingResponse:
    """Wrap an SSE event iterator with the required media type and headers."""
    return StreamingResponse(
        events,
        media_type=SSE_MEDIA_TYPE,
        headers=SSE_HEADERS,
    )


ASK_STREAM_UNAUTHORIZED_RESPONSE = {
    "description": "Missing, invalid, expired, or user-less Bearer token.",
    "content": {
        "application/json": {
            "example": {"detail": "Could not validate credentials"},
        }
    },
}
ASK_STREAM_VALIDATION_RESPONSE = {
    "description": "The question failed validation or an input guardrail.",
}
ASK_STREAM_RETRIEVAL_UNAVAILABLE_RESPONSE = {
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
    "/ask/stream",
    status_code=status.HTTP_200_OK,
    tags=["Ask"],
    summary=(
        "Stream an authenticated grounded answer as server-sent events"
    ),
    description=(
        "Reuses the /ask input guardrails, owned-conversation lookup and "
        "four-turn history, best-effort follow-up query rewriting, owned "
        "pgvector retrieval, grounded prompt construction, citation "
        "validation, and response safety checks. The provider call is streamed "
        "as SSE events in order: repeated `token` events with "
        "`{\"text\": \"...\"}`, one `sources` event with "
        "`{\"sources\": [...]}`, then one `done` event with `{}`. Fabricated "
        "or out-of-range citation markers are removed before tokens are sent, "
        "and only chunks actually supplied to the model can become sources. A "
        "mid-stream failure emits one safe `error` event and closes cleanly. "
        "The conversation turn is persisted only after the provider stream "
        "completes successfully; disconnecting closes the provider stream and "
        "persists nothing."
    ),
    response_description=(
        "A text/event-stream response containing token, sources, and done "
        "events, or a safe error event if a mid-stream failure occurs."
    ),
    responses={
        200: {
            "description": (
                "Server-sent events: token events, then sources, then done."
            ),
            "content": {
                "text/event-stream": {
                    "schema": {"type": "string"},
                    "example": (
                        "event: token\n"
                        "data: {\"text\":\"The launch is December 20. [1]\"}\n\n"
                        "event: sources\n"
                        "data: {\"sources\":[{\"document_id\":"
                        "\"4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c\","
                        "\"chunk_index\":0,"
                        "\"snippet\":\"The TaskFlow launch is on December 20.\"}]}\n\n"
                        "event: done\n"
                        "data: {}\n\n"
                    ),
                }
            },
        },
        401: ASK_STREAM_UNAUTHORIZED_RESPONSE,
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
        422: ASK_STREAM_VALIDATION_RESPONSE,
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
        503: ASK_STREAM_RETRIEVAL_UNAVAILABLE_RESPONSE,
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
async def ask_question_stream(
    payload: AskRequest,
    db: DbSession,
    current_user: CurrentUser,
    embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service)],
    ai_service: Annotated[AIService, Depends(get_ai_service)],
) -> StreamingResponse:
    """Retrieve owned chunks and stream a grounded, cited answer."""
    started_at = time.perf_counter()

    guard = evaluate_input(payload.question)
    if guard.status is GuardrailStatus.REJECTED:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=guard.reason,
        )
    question = guard.text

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

    owned_document_ids = list(
        db.scalars(
            select(Document.id).where(Document.user_id == current_user.id)
        ).all()
    )

    if not owned_document_ids:
        return _streaming_response(
            _stream_refusal_response(
                db,
                conversation,
                user_id=current_user.id,
                question=question,
            )
        )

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
        return _streaming_response(
            _stream_refusal_response(
                db,
                conversation,
                user_id=current_user.id,
                question=question,
            )
        )

    try:
        if history_turns:
            stream_obj = await ai_service.ask_grounded_stream(
                question,
                chunks,
                history=history_turns,
            )
        else:
            stream_obj = await ai_service.ask_grounded_stream(
                question,
                chunks,
            )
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

    return _streaming_response(
        _stream_grounded_response(
            stream_obj,
            db,
            conversation,
            user_id=current_user.id,
            question=question,
            ai_service=ai_service,
            started_at=started_at,
            retrieved_chunks=tuple(chunks),
        )
    )
