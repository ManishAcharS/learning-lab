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

from app.ai.retrieval import (
    InvalidRetrievalInput,
    RetrievalError,
    retrieve,
)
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
