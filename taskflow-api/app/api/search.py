"""``POST /search``: authenticated similarity search over owned chunks.

Identity comes only from the existing Bearer-token dependency. The request
schema has no ``user_id`` field, so a caller cannot choose another owner. The
retrieval query applies ``documents.user_id`` inside SQL, before ranking and
limiting, and treats client-supplied document IDs as a filter only.

Failures follow the application's ``{"detail": ...}`` convention and never
forward provider messages, credentials, chunk text, or SQL details.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ai_service import AIService, AIServiceError, get_ai_service
from app.ai.prompting import InvalidPromptInput, PromptTemplateError
from app.ai.retrieval import (
    InvalidRetrievalInput,
    RetrievalError,
    retrieve,
)
from app.services.guardrails import GuardrailStatus, evaluate_input
from deps import DbSession, get_current_active_user
from embedding_service import EmbeddingService, EmbeddingServiceError, get_embedding_service
from models import User

router = APIRouter()

CurrentUser = Annotated[User, Depends(get_current_active_user)]

MAX_QUESTION_LENGTH = 2000
MAX_DOCUMENT_ID_LENGTH = 64


class SearchRequest(BaseModel):
    """Untrusted search input; ownership is never accepted from the body."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "When is the TaskFlow launch?",
                "document_ids": ["4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c"],
                "k": 5,
            }
        }
    )

    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        description=(
            "Search question, 1-2000 characters after trimming. It is embedded "
            "as a query and never used as SQL or application instructions."
        ),
        examples=["When is the TaskFlow launch?"],
    )
    document_ids: list[
        Annotated[str, Field(min_length=1, max_length=MAX_DOCUMENT_ID_LENGTH)]
    ] = Field(
        default_factory=list,
        description=(
            "Optional document IDs to restrict the search. They are not proof "
            "of ownership: another user's ID is filtered out by the SQL query. "
            "An empty list returns no results."
        ),
        examples=[["4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c"]],
    )
    k: int = Field(
        default=5,
        gt=0,
        description="Maximum number of chunks to return, ordered best first.",
        examples=[5],
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank questions."""
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty or whitespace-only")
        return value


class SearchResult(BaseModel):
    """One ranked chunk with its source identity and similarity score."""

    text: str = Field(
        description="Stored chunk text. Returned only to the authenticated owner.",
        examples=["The TaskFlow launch is on December 20."],
    )
    similarity: float = Field(
        description=(
            "Cosine similarity (``1 - cosine distance``). Higher is more "
            "relevant; results are returned in descending order."
        ),
        examples=[0.93],
    )
    document_id: str = Field(
        description="Source document ID that passed the SQL ownership filter.",
        examples=["4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c"],
    )
    chunk_index: int = Field(
        ge=0,
        description="Zero-based position of the chunk in its source document.",
        examples=[0],
    )


class SearchResponse(BaseModel):
    """The trimmed question and its ranked, owned chunks."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "When is the TaskFlow launch?",
                "results": [
                    {
                        "text": "The TaskFlow launch is on December 20.",
                        "similarity": 0.93,
                        "document_id": "4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c",
                        "chunk_index": 0,
                    }
                ],
            }
        }
    )

    question: str = Field(
        description="Question after trimming, echoed back for correlation.",
        examples=["When is the TaskFlow launch?"],
    )
    results: list[SearchResult] = Field(
        description="Owned chunks ordered by descending cosine similarity.",
        default_factory=list,
    )


class AnswerSource(BaseModel):
    """One retrieved chunk that was numbered in the grounded prompt."""

    text: str = Field(
        description="Chunk text supplied to the model as untrusted context.",
        examples=["The TaskFlow launch is on December 20."],
    )
    similarity: float = Field(
        description="Cosine similarity (``1 - cosine distance``).",
        examples=[0.93],
    )
    document_id: str = Field(
        description="Source document ID that passed the SQL ownership filter.",
        examples=["4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c"],
    )
    chunk_index: int = Field(
        ge=0,
        description="Zero-based position of the chunk in its source document.",
        examples=[0],
    )


class AnswerMetadata(BaseModel):
    """Non-sensitive generation metadata."""

    prompt_version: str = Field(
        description="Versioned grounded-answer prompt identifier.",
        examples=["answer_v1"],
    )


class GroundedAnswerResponse(BaseModel):
    """A grounded answer and the retrieved chunks that supported it."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "When is the TaskFlow launch?",
                "answer": "The TaskFlow launch is on December 20. [1]",
                "source_refs": ["[1] 4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c#0"],
                "uncertainty": "",
                "sources": [
                    {
                        "text": "The TaskFlow launch is on December 20.",
                        "similarity": 0.93,
                        "document_id": "4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c",
                        "chunk_index": 0,
                    }
                ],
                "metadata": {"prompt_version": "answer_v1"},
            }
        }
    )

    question: str = Field(
        description="Question after trimming, echoed back for correlation.",
        examples=["When is the TaskFlow launch?"],
    )
    answer: str = Field(
        description=(
            "Grounded Markdown answer. Citations like [1] refer to "
            "``sources[0]``; when the answer is absent the model replies "
            "exactly 'I don't know based on the documents'."
        )
    )
    source_refs: list[str] = Field(
        description="Real chunk references cited by the answer; empty on refusal.",
        default_factory=list,
    )
    uncertainty: str = Field(
        description="Short uncertainty note, or an empty string.",
        default="",
    )
    sources: list[AnswerSource] = Field(
        description=(
            "Retrieved chunks numbered in the grounded prompt, in citation "
            "order; [n] refers to ``sources[n - 1]``."
        ),
        default_factory=list,
    )
    metadata: AnswerMetadata = Field(
        description="Safe generation metadata; internal prompts are never exposed."
    )


SEARCH_UNAUTHORIZED_RESPONSE = {
    "description": "Missing, malformed, expired, or invalid Bearer token.",
    "content": {
        "application/json": {
            "example": {"detail": "Could not validate credentials"},
        }
    },
}
SEARCH_VALIDATION_RESPONSE = {
    "description": "The question, document IDs, or k failed validation.",
}
SEARCH_BACKEND_UNAVAILABLE_RESPONSE = {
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
SEARCH_PROVIDER_FAILURE_RESPONSE = {
    "description": "The existing embedding service could not embed the question.",
    "content": {
        "application/json": {
            "example": {"detail": "Embedding service unavailable"},
        }
    },
}


@router.post(
    "/search",
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    tags=["Search"],
    summary="Search owned document chunks by similarity",
    description=(
        "Embeds the authenticated caller's question with the existing embedding "
        "service and ranks stored chunks with pgvector cosine distance. Only "
        "chunks belonging to documents owned by the authenticated user are "
        "eligible; the ownership filter runs inside the SQL query before "
        "ordering and limiting, and client-supplied document IDs are a filter "
        "only, never proof of ownership. Results carry chunk text, similarity "
        "(``1 - cosine distance``), source document ID, and chunk index."
    ),
    response_description=(
        "The trimmed question and its owned chunks, most similar first."
    ),
    responses={
        401: SEARCH_UNAUTHORIZED_RESPONSE,
        422: SEARCH_VALIDATION_RESPONSE,
        500: {
            "description": (
                "The question embedding does not match the stored vector width."
            )
        },
        502: SEARCH_PROVIDER_FAILURE_RESPONSE,
        503: SEARCH_BACKEND_UNAVAILABLE_RESPONSE,
    },
)
async def search_documents(
    payload: SearchRequest,
    db: DbSession,
    current_user: CurrentUser,
    embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service)],
) -> SearchResponse:
    """Return the current user's most similar chunks for one question."""
    try:
        chunks = await retrieve(
            payload.question,
            payload.document_ids,
            k=payload.k,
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

    return SearchResponse(
        question=payload.question,
        results=[
            SearchResult(
                text=chunk.text,
                similarity=chunk.similarity,
                document_id=chunk.document_id,
                chunk_index=chunk.chunk_index,
            )
            for chunk in chunks
        ],
    )


ANSWER_METADATA_RESPONSE = {
    "description": "Provider failure mapped to a safe HTTP error.",
    "content": {
        "application/json": {
            "example": {"detail": "AI service unavailable"},
        }
    },
}


@router.post(
    "/search/answer",
    response_model=GroundedAnswerResponse,
    status_code=status.HTTP_200_OK,
    tags=["Search"],
    summary="Answer a question from owned document chunks",
    description=(
        "Retrieves owned chunks through the same ownership-filtered similarity "
        "search as POST /search, builds the versioned grounded-answer prompt "
        "(answer_v1) with the chunks that fit the context budget, and asks the "
        "existing AI provider to answer only from those numbered chunks. "
        "Citations like [1] refer to ``sources[0]``. The response metadata "
        "includes only the prompt version; the internal prompt and provider "
        "configuration are never returned."
    ),
    response_description=(
        "The grounded answer, its real source references, the retrieved chunks "
        "used as context, and safe metadata."
    ),
    responses={
        401: SEARCH_UNAUTHORIZED_RESPONSE,
        422: SEARCH_VALIDATION_RESPONSE,
        429: ANSWER_METADATA_RESPONSE,
        500: {
            "description": (
                "The question embedding or grounded prompt could not be built."
            )
        },
        502: ANSWER_METADATA_RESPONSE,
        503: SEARCH_BACKEND_UNAVAILABLE_RESPONSE,
        504: ANSWER_METADATA_RESPONSE,
    },
)
async def answer_documents(
    payload: SearchRequest,
    db: DbSession,
    current_user: CurrentUser,
    embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service)],
    ai_service: Annotated[AIService, Depends(get_ai_service)],
) -> GroundedAnswerResponse:
    """Retrieve owned chunks and answer strictly from that context."""
    guard = evaluate_input(payload.question)
    if guard.status is GuardrailStatus.REJECTED:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=guard.reason,
        )
    question = guard.text

    try:
        chunks = await retrieve(
            question,
            payload.document_ids,
            k=payload.k,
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

    answer = grounded.answer
    return GroundedAnswerResponse(
        question=question,
        answer=answer.answer,
        source_refs=list(answer.source_refs),
        uncertainty=answer.uncertainty,
        sources=[
            AnswerSource(
                text=chunk.text,
                similarity=chunk.similarity,
                document_id=chunk.document_id,
                chunk_index=chunk.chunk_index,
            )
            for chunk in grounded.included_chunks
        ],
        metadata=AnswerMetadata(prompt_version=grounded.prompt_version),
    )
