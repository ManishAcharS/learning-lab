"""Document lifecycle routes: owner-only delete and synchronous reindex.

Deletion removes the document row and every stored chunk/vector in one
transaction. Reindexing reuses the shared ingestion pipeline with the
unchanged-content shortcut disabled, so old chunks and vectors are replaced
atomically and a provider or database failure rolls the whole operation back.

Missing documents and documents owned by another user both return 404 so the
endpoint never confirms that another user's document ID exists.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError

from app.ai.ingest import (
    ACTIVE_INGEST_STATUSES,
    INGEST_STATUS_COMPLETED,
    SAFE_GENERIC_INGESTION_ERROR,
    EmbeddingDimensionMismatch,
    IngestionError,
    InvalidIngestionInput,
    ingest_document_text,
    safe_ingestion_error,
)
from deps import DbSession, get_current_active_user
from embedding_service import (
    EmbeddingService,
    EmbeddingServiceError,
    get_embedding_service,
)
from models import Document, DocumentChunk, User
from observability import get_logger

logger = get_logger()
router = APIRouter()

CurrentUser = Annotated[User, Depends(get_current_active_user)]

DOCUMENT_NOT_FOUND_DETAIL = "Document not found"
DOCUMENT_IN_PROGRESS_DETAIL = "Document ingestion is already in progress"
DATABASE_ERROR_DETAIL = "Database operation failed"


class DocumentReindexResponse(BaseModel):
    """Result of a synchronous, owner-only document reindex."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "document_id": "4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c",
                "status": "updated",
                "chunk_count": 12,
                "content_hash": "a" * 64,
                "embedding_dimensions": 3072,
            }
        }
    )

    document_id: str = Field(
        description="Persisted document identifier that was reindexed.",
        examples=["4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c"],
    )
    status: str = Field(
        description="Ingestion result status for the replacement chunks.",
        examples=["updated"],
    )
    chunk_count: int = Field(
        ge=0,
        description="Number of chunks and vectors stored after reindexing.",
        examples=[12],
    )
    content_hash: str = Field(
        description="SHA-256 digest of the normalized document text.",
        examples=["a" * 64],
    )
    embedding_dimensions: int = Field(
        description="Width of each stored embedding vector.",
        examples=[3072],
    )


DOCUMENT_UNAUTHORIZED_RESPONSE = {
    "description": "Missing, invalid, expired, or user-less Bearer token.",
    "content": {
        "application/json": {
            "example": {"detail": "Could not validate credentials"},
        }
    },
}
DOCUMENT_NOT_FOUND_RESPONSE = {
    "description": (
        "No document exists with the requested ID for the authenticated owner."
    ),
    "content": {
        "application/json": {
            "example": {"detail": DOCUMENT_NOT_FOUND_DETAIL},
        }
    },
}
DOCUMENT_DATABASE_ERROR_RESPONSE = {
    "description": "A database operation failed; details are logged server-side.",
    "content": {
        "application/json": {
            "example": {"detail": DATABASE_ERROR_DETAIL},
        }
    },
}


def _get_owned_document_for_update(db: DbSession, document_id: str, user_id: int):
    """Return the caller's document with a row lock, or None.

    Both a missing document and another user's document return None so the
    caller can answer with the same 404 without revealing document existence.
    """
    return db.scalar(
        select(Document)
        .where(
            Document.id == document_id,
            Document.user_id == user_id,
        )
        .with_for_update()
    )


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Documents"],
    summary="Delete an owned document and its indexed chunks",
    description=(
        "Deletes the authenticated owner's document row and all of its stored "
        "chunk rows and vectors in one transaction. Only the owner may delete "
        "a document; a missing document and another user's document both "
        "return 404. On success the response has no body."
    ),
    response_description="The document and its chunks were deleted.",
    responses={
        401: DOCUMENT_UNAUTHORIZED_RESPONSE,
        404: DOCUMENT_NOT_FOUND_RESPONSE,
        500: DOCUMENT_DATABASE_ERROR_RESPONSE,
    },
)
def delete_document(
    document_id: str,
    db: DbSession,
    current_user: CurrentUser,
) -> None:
    """Delete one owned document and all of its chunks atomically."""
    try:
        document = _get_owned_document_for_update(
            db,
            document_id,
            current_user.id,
        )
        if document is None:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=DOCUMENT_NOT_FOUND_DETAIL,
            )

        # Delete chunks explicitly before the parent row so both SQLite and
        # PostgreSQL remove every vector in the same transaction, while also
        # keeping the database-level ON DELETE CASCADE as a safety net.
        db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id == document_id
            )
        )
        db.execute(
            delete(Document).where(
                Document.id == document_id,
                Document.user_id == current_user.id,
            )
        )
        db.commit()
    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "document.delete failed document_id=%s error_type=%s",
            document_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=DATABASE_ERROR_DETAIL,
        ) from None


@router.post(
    "/documents/{document_id}/reindex",
    response_model=DocumentReindexResponse,
    status_code=status.HTTP_200_OK,
    tags=["Documents"],
    summary="Reindex an owned document",
    description=(
        "Verifies ownership, replaces all stored chunks and vectors for the "
        "document through the existing ingestion pipeline even when the text "
        "is unchanged, preserves the original document row, and commits the "
        "replacement atomically. A provider or database failure rolls back to "
        "the prior chunks. Returns the ingestion status, chunk count, content "
        "hash, and embedding width."
    ),
    response_description=(
        "The document ID, ingestion status, chunk count, content hash, and "
        "embedding dimensions."
    ),
    responses={
        401: DOCUMENT_UNAUTHORIZED_RESPONSE,
        404: DOCUMENT_NOT_FOUND_RESPONSE,
        409: {
            "description": "A background ingestion job is already active.",
            "content": {
                "application/json": {
                    "example": {"detail": DOCUMENT_IN_PROGRESS_DETAIL},
                }
            },
        },
        422: {
            "description": "The document has no usable text to index.",
            "content": {
                "application/json": {
                    "example": {
                        "detail": "Document contains no usable text.",
                    }
                }
            },
        },
        500: DOCUMENT_DATABASE_ERROR_RESPONSE,
        502: {
            "description": "The embedding provider failed safely.",
            "content": {
                "application/json": {
                    "example": {"detail": "Embedding service unavailable"},
                }
            },
        },
        503: {
            "description": "The embedding service is unavailable or not configured.",
            "content": {
                "application/json": {
                    "example": {"detail": "Embedding service unavailable"},
                }
            },
        },
    },
)
async def reindex_document(
    document_id: str,
    db: DbSession,
    current_user: CurrentUser,
    embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service)],
) -> DocumentReindexResponse:
    """Replace one owned document's chunks and vectors atomically."""
    try:
        document = _get_owned_document_for_update(
            db,
            document_id,
            current_user.id,
        )
        if document is None:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=DOCUMENT_NOT_FOUND_DETAIL,
            )
        if (
            document.ingest_job_id
            and document.ingest_status in ACTIVE_INGEST_STATUSES
        ):
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=DOCUMENT_IN_PROGRESS_DETAIL,
            )

        result = await ingest_document_text(
            db,
            document_id=document.id,
            filename=document.filename,
            text=document.text,
            embedding_service=embedding_service,
            force=True,
            require_existing=True,
        )
        # Reindexing is synchronous, so the document is complete on success.
        # Keep the original row, owner, timestamps, and job history intact.
        document.ingest_status = INGEST_STATUS_COMPLETED
        document.ingest_error = None
        db.commit()
    except HTTPException:
        raise
    except EmbeddingServiceError as exc:
        db.rollback()
        logger.error(
            "document.reindex failed document_id=%s outcome=embedding_error "
            "error_type=%s",
            document_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.public_detail,
        ) from None
    except (InvalidIngestionInput, EmbeddingDimensionMismatch) as exc:
        db.rollback()
        logger.error(
            "document.reindex failed document_id=%s outcome=invalid_input "
            "error_type=%s",
            document_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=safe_ingestion_error(exc),
        ) from None
    except IngestionError as exc:
        db.rollback()
        logger.error(
            "document.reindex failed document_id=%s outcome=ingestion_error "
            "error_type=%s",
            document_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=safe_ingestion_error(exc),
        ) from None
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "document.reindex failed document_id=%s outcome=database_error "
            "error_type=%s",
            document_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=DATABASE_ERROR_DETAIL,
        ) from None
    except Exception as exc:  # noqa: BLE001 - map to a safe public error
        db.rollback()
        logger.error(
            "document.reindex failed document_id=%s outcome=unexpected_error "
            "error_type=%s",
            document_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=SAFE_GENERIC_INGESTION_ERROR,
        ) from None

    return DocumentReindexResponse(
        document_id=result.document_id,
        status=result.status,
        chunk_count=result.chunk_count,
        content_hash=result.content_hash,
        embedding_dimensions=result.embedding_dimensions,
    )
