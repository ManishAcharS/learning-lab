"""Secure, PostgreSQL/pgvector similarity search over document chunks.

The module embeds one question with the existing
:class:`~embedding_service.EmbeddingService`, then ranks the question against
stored chunk vectors with pgvector's cosine-distance operator (``<=>``).

Security
--------
Document IDs supplied by a client are treated only as an optional filter, never
as proof of ownership. The query joins ``document_chunks`` to ``documents`` and
filters on ``documents.user_id`` *before* ordering and limiting, so another
user's chunks can never enter the candidate set even when their document ID is
supplied. No application-side result filtering is relied upon.

Portability
-----------
Retrieval uses pgvector operators and a ``vector(3072)`` cast, so it runs only on
PostgreSQL with the ``vector`` extension. SQLite keeps working for uploads,
ingestion, and the rest of the API, but this module refuses to pretend SQLite can
perform vector search; callers receive :class:`RetrievalBackendUnavailable`.

Scoring
-------
``<=>` returns cosine *distance* (``1 - cosine similarity``). The public result
reports ``1 - distance``, i.e. a similarity score, so the most relevant chunk has
the highest score and results are returned in descending relevance.

This query ranks full-precision ``vector(3072)`` values rather than casting to
``halfvec``. Exact scoring keeps ownership-filtered results complete for the
current corpus; the migration's ``halfvec(3072)`` HNSW expression index is not
used by this query and remains available for a future approximate-search path.

The caller owns the session. No commit, flush, or write is performed here.
Provider failures propagate as :class:`~embedding_service.EmbeddingServiceError`
so the API can map them to safe responses.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import bindparam, select, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Session
from sqlalchemy.types import Text

from embedding_config import EMBEDDING_DIMENSIONS
from embedding_service import EmbeddingService
from models import Document
from observability import get_logger

logger = get_logger()

POSTGRESQL_DIALECT = "postgresql"
MAX_QUESTION_LENGTH = 2000
MAX_DOCUMENT_ID_LENGTH = 64
LEXICAL_WEIGHT = 0.5
MAX_LEXICAL_TERMS = 64
_LEXICAL_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")

# ``:dimensions`` cannot be bound as a SQL parameter in a type modifier, so the
# validated integer constant is rendered into the statement. It is never taken
# from user input.
RETRIEVAL_SQL = f"""
    SELECT
        dc.document_id AS document_id,
        dc.chunk_index AS chunk_index,
        dc.text AS text,
        1 - (
            dc.embedding <=> CAST(:query_embedding AS vector({EMBEDDING_DIMENSIONS}))
        ) AS similarity
    FROM document_chunks AS dc
    JOIN documents AS d ON d.id = dc.document_id
    WHERE d.user_id = :user_id
      AND dc.document_id = ANY(:document_ids)
    ORDER BY
        (
            dc.embedding <=> CAST(:query_embedding AS vector({EMBEDDING_DIMENSIONS}))
        ) - CAST(:lexical_weight AS double precision) * (
            CASE
                WHEN :lexical_query = '' THEN 0.0
                ELSE ts_rank_cd(
                    to_tsvector('english', dc.text),
                    to_tsquery('english', :lexical_query),
                    32
                )
            END
        ) ASC,
        dc.document_id ASC,
        dc.chunk_index ASC
    LIMIT :k
"""


class RetrievalError(Exception):
    """Base class for safe, user-facing retrieval failures."""

    status_code = 502
    public_detail = "Similarity search unavailable"


class RetrievalBackendUnavailable(RetrievalError):
    """The active database cannot perform pgvector similarity search."""

    status_code = 503
    public_detail = "Similarity search requires PostgreSQL with pgvector"


class RetrievalDimensionError(RetrievalError):
    """The question vector does not match the stored embedding width."""

    status_code = 500
    public_detail = "Similarity search is misconfigured"


class InvalidRetrievalInput(ValueError):
    """The supplied question, document IDs, limit, or user ID is invalid."""


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """One ranked chunk with its source and cosine-similarity score."""

    document_id: str
    chunk_index: int
    text: str
    similarity: float


def _validate_question(question: str) -> str:
    if not isinstance(question, str):
        raise InvalidRetrievalInput("question must be a string")
    question = question.strip()
    if not question:
        raise InvalidRetrievalInput("question must not be empty or whitespace-only")
    if len(question) > MAX_QUESTION_LENGTH:
        raise InvalidRetrievalInput(
            f"question must be at most {MAX_QUESTION_LENGTH} characters"
        )
    return question


def _validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int):
        raise InvalidRetrievalInput("k must be an integer")
    if k <= 0:
        raise InvalidRetrievalInput("k must be a positive integer")
    return k


def _validate_user_id(user_id: int) -> int:
    if isinstance(user_id, bool) or not isinstance(user_id, int):
        raise InvalidRetrievalInput("user_id must be an integer")
    if user_id <= 0:
        raise InvalidRetrievalInput("user_id must be a positive integer")
    return user_id


def _validate_document_ids(document_ids: Sequence[str]) -> list[str]:
    """Validate and deduplicate IDs while preserving the caller's order."""
    if isinstance(document_ids, (str, bytes)) or not isinstance(
        document_ids, Sequence
    ):
        raise InvalidRetrievalInput("document_ids must be a sequence of strings")

    validated: list[str] = []
    seen: set[str] = set()
    for document_id in document_ids:
        if not isinstance(document_id, str) or not document_id.strip():
            raise InvalidRetrievalInput(
                "document_ids must contain non-empty strings"
            )
        if len(document_id) > MAX_DOCUMENT_ID_LENGTH:
            raise InvalidRetrievalInput(
                f"document_ids must be at most {MAX_DOCUMENT_ID_LENGTH} characters"
            )
        if document_id not in seen:
            seen.add(document_id)
            validated.append(document_id)
    return validated


def _require_postgresql(db: Session) -> None:
    """Reject dialects that cannot execute pgvector operators."""
    bind = db.get_bind()
    dialect = getattr(getattr(bind, "dialect", None), "name", None)
    if dialect != POSTGRESQL_DIALECT:
        raise RetrievalBackendUnavailable()


def _vector_literal(vector: Sequence[float]) -> str:
    """Render a validated vector for an explicit ``CAST(... AS vector(n))``."""
    return "[" + ",".join(format(float(value), ".17g") for value in vector) + "]"


def _lexical_query(question: str) -> str:
    """Build a safe OR-query string from unique alphanumeric question terms."""
    terms: list[str] = []
    seen: set[str] = set()
    for match in _LEXICAL_TOKEN_PATTERN.finditer(question):
        term = match.group(0).casefold()
        if term in seen:
            continue
        seen.add(term)
        terms.append(term)
        if len(terms) >= MAX_LEXICAL_TERMS:
            break
    return " | ".join(terms)


def existing_owned_document_ids(
    db: Session,
    *,
    user_id: int,
    document_ids: Sequence[str],
) -> set[str]:
    """Return which candidate documents still exist and belong to the owner.

    Citation resolution calls this after generation to guard against a
    concurrent delete that committed while retrieval or the LLM call was in
    flight. The query repeats the ownership predicate, so filtering can never
    re-introduce another user's document.
    """
    candidate_ids = list(dict.fromkeys(document_ids))
    if not candidate_ids:
        return set()
    return set(
        db.scalars(
            select(Document.id).where(
                Document.user_id == user_id,
                Document.id.in_(candidate_ids),
            )
        ).all()
    )


async def retrieve(
    question: str,
    document_ids: Sequence[str],
    *,
    k: int = 5,
    user_id: int,
    db: Session,
    embedding_service: EmbeddingService,
) -> list[RetrievedChunk]:
    """Return the authenticated user's most similar chunks, best first.

    Args:
        question: Non-blank search question, at most 2,000 characters after
            trimming.
        document_ids: Document IDs to search, treated as an optional filter.
            Empty input returns an empty result without an embedding call.
        k: Positive maximum number of chunks to return.
        user_id: Authenticated owner ID. Only chunks whose parent document has
            this ``documents.user_id`` are eligible.
        db: Caller-owned SQLAlchemy session bound to PostgreSQL.
        embedding_service: Existing embedding service; the question is embedded
            with its query task type.

    Returns:
        Chunks ordered by the hybrid cosine-distance plus bounded lexical score,
        each carrying its text, source document ID, chunk index, and
        ``1 - cosine distance`` score.

    Raises:
        InvalidRetrievalInput: A question, document ID, ``k``, or user ID is
            invalid.
        RetrievalBackendUnavailable: The session is not PostgreSQL.
        RetrievalDimensionError: The question vector is not 3,072-dimensional.
        EmbeddingServiceError: The existing embedding service failed safely.
    """
    question = _validate_question(question)
    k = _validate_k(k)
    user_id = _validate_user_id(user_id)
    validated_ids = _validate_document_ids(document_ids)

    # No documents to search: no provider spend and no SQL round trip.
    if not validated_ids:
        return []

    _require_postgresql(db)

    vector = await embedding_service.embed_query(question)
    if len(vector) != EMBEDDING_DIMENSIONS:
        logger.error(
            "retrieval.failed outcome=dimension_mismatch expected=%s actual=%s",
            EMBEDDING_DIMENSIONS,
            len(vector),
            extra={"retrieval_outcome": "dimension_mismatch"},
        )
        raise RetrievalDimensionError()

    started_at = time.perf_counter()
    statement = text(RETRIEVAL_SQL).bindparams(
        bindparam("document_ids", type_=ARRAY(Text())),
    )
    rows = db.execute(
        statement,
        {
            "query_embedding": _vector_literal(vector),
            "document_ids": validated_ids,
            "user_id": user_id,
            "k": k,
            "lexical_query": _lexical_query(question),
            "lexical_weight": LEXICAL_WEIGHT,
        },
    ).all()

    results = [
        RetrievedChunk(
            document_id=row.document_id,
            chunk_index=row.chunk_index,
            text=row.text,
            similarity=float(row.similarity),
        )
        for row in rows
    ]

    logger.info(
        "retrieval.completed documents=%s k=%s results=%s duration_ms=%s",
        len(validated_ids),
        k,
        len(results),
        round((time.perf_counter() - started_at) * 1000, 2),
        extra={
            "retrieval_outcome": "completed",
            "retrieval_result_count": len(results),
        },
    )
    return results
