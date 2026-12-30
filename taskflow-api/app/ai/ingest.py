"""Idempotent document ingestion into PostgreSQL/pgvector.

The pipeline reuses the existing stages instead of reimplementing them:

1. :mod:`document_extractor` loads TXT, Markdown, or text-based PDF bytes.
2. :mod:`text_normalization` cleans the extracted text.
3. :mod:`text_chunking` creates deterministic, overlapping chunks.
4. :mod:`embedding_service` embeds unique uncached chunks.
5. This module replaces the document's stored chunks in one savepoint.

Idempotency is based on the SHA-256 of the normalized text. Re-ingesting
unchanged content returns ``unchanged`` without calling the embedding provider
or writing rows. Changed content is embedded first, then the old document row
and all of its chunks are updated/replaced atomically, so a failure cannot leave
a mix of old and new chunks.

The caller owns the session transaction. Successful ingestion is flushed but
not committed; call ``session.commit()`` when the surrounding unit of work is
complete. On failure the nested savepoint is rolled back automatically.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from document_extractor import (
    DEFAULT_MAX_BYTES,
    DocumentFormat,
    ExtractedDocument,
    ExtractionStatus,
    extract_document,
    extract_document_bytes,
)
from embedding_config import EMBEDDING_DIMENSIONS
from embedding_service import (
    ChunkEmbedding,
    EmbeddingService,
    EmbeddingServiceError,
)
from models import Document, DocumentChunk
from observability import get_logger
from text_chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    TextChunk,
    chunk_text,
)
from text_normalization import normalize_text

logger = get_logger()

MAX_DOCUMENT_ID_LENGTH = 64
MAX_FILENAME_LENGTH = 255
STATUS_CREATED = "created"
STATUS_UPDATED = "updated"
STATUS_UNCHANGED = "unchanged"

INGEST_STATUS_PENDING = "pending"
INGEST_STATUS_PROCESSING = "processing"
INGEST_STATUS_COMPLETED = "completed"
INGEST_STATUS_FAILED = "ingest_failed"
ACTIVE_INGEST_STATUSES = frozenset(
    {INGEST_STATUS_PENDING, INGEST_STATUS_PROCESSING}
)

SAFE_GENERIC_INGESTION_ERROR = "Document ingestion failed."
SAFE_DATABASE_INGESTION_ERROR = (
    "Document ingestion failed because of a database error."
)
SAFE_DIMENSION_ERROR = "Embedding dimension does not match the document schema."


class IngestionError(Exception):
    """Base class for safe ingestion failures."""


class InvalidIngestionInput(IngestionError, ValueError):
    """The document identifier, filename, or embedding result is invalid."""


class EmbeddingDimensionMismatch(IngestionError):
    """The provider returned vectors that do not match the database schema."""


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Summary of one idempotent ingestion attempt."""

    document_id: str
    status: str
    chunk_count: int
    content_hash: str
    embedding_dimensions: int = EMBEDDING_DIMENSIONS


def _validate_document_id(document_id: str) -> str:
    if not isinstance(document_id, str) or not document_id.strip():
        raise InvalidIngestionInput("document_id must be a non-empty string")
    if len(document_id) > MAX_DOCUMENT_ID_LENGTH:
        raise InvalidIngestionInput(
            f"document_id must be at most {MAX_DOCUMENT_ID_LENGTH} characters"
        )
    return document_id


def _safe_filename(filename: str) -> str:
    if not isinstance(filename, str) or not filename.strip():
        raise InvalidIngestionInput("filename must be a non-empty string")
    return filename.strip()[:MAX_FILENAME_LENGTH]


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_hash(text: str) -> str:
    """Return the stable SHA-256 digest used for unchanged-content detection."""
    return _content_hash(text)


async def ingest_document_text(
    db: Session,
    *,
    document_id: str,
    filename: str,
    text: str,
    embedding_service: EmbeddingService,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    force: bool = False,
    require_existing: bool = False,
) -> IngestionResult:
    """Ingest already-extracted text through the shared chunk/embed/store steps.

    Uploads persist normalized text, so the background worker does not need to
    reparse the original file or trust its original extension. Normalization is
    still applied here so the pipeline remains the single source of truth.

    ``force`` bypasses the unchanged-content shortcut so a reindex replaces the
    stored chunks and vectors even when the text digest is unchanged.
    ``require_existing`` prevents a background worker from recreating a
    document that was deleted while its embedding request was in flight.
    """
    extracted = ExtractedDocument(
        text=text,
        filename=filename,
        format=DocumentFormat.TXT,
        page_count=None,
        status=ExtractionStatus.SUCCESS,
    )
    return await _ingest_extracted(
        db,
        document_id=document_id,
        filename=filename,
        extracted=extracted,
        embedding_service=embedding_service,
        chunk_size=chunk_size,
        overlap=overlap,
        force=force,
        require_existing=require_existing,
    )


async def ingest_document_file(
    db: Session,
    *,
    document_id: str,
    path: str | Path,
    embedding_service: EmbeddingService,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> IngestionResult:
    """Load a local document, then ingest its normalized chunks."""
    source = Path(path)
    extracted = extract_document(source, max_bytes=max_bytes)
    return await _ingest_extracted(
        db,
        document_id=document_id,
        filename=source.name,
        extracted=extracted,
        embedding_service=embedding_service,
        chunk_size=chunk_size,
        overlap=overlap,
    )


async def ingest_document_bytes(
    db: Session,
    *,
    document_id: str,
    filename: str,
    data: bytes,
    embedding_service: EmbeddingService,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> IngestionResult:
    """Extract in-memory document bytes, then ingest their normalized chunks."""
    extracted = extract_document_bytes(
        data,
        filename=filename,
        max_bytes=max_bytes,
    )
    return await _ingest_extracted(
        db,
        document_id=document_id,
        filename=filename,
        extracted=extracted,
        embedding_service=embedding_service,
        chunk_size=chunk_size,
        overlap=overlap,
    )


async def _ingest_extracted(
    db: Session,
    *,
    document_id: str,
    filename: str,
    extracted: ExtractedDocument,
    embedding_service: EmbeddingService,
    chunk_size: int,
    overlap: int,
    force: bool = False,
    require_existing: bool = False,
) -> IngestionResult:
    document_id = _validate_document_id(document_id)
    filename = _safe_filename(filename)

    normalized = normalize_text(extracted.text)
    if not normalized:
        raise InvalidIngestionInput("document contains no usable text")

    content_hash = _content_hash(normalized)
    chunks = chunk_text(
        normalized,
        document_id,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    if not chunks:
        raise InvalidIngestionInput("document produced no chunks")

    # Lock the document row for the duration of the embedding call. Deleting
    # or reindexing the same document must wait instead of racing the worker.
    existing = db.get(Document, document_id, with_for_update=True)
    if require_existing and existing is None:
        raise InvalidIngestionInput("document no longer exists")
    if (
        not force
        and existing is not None
        and existing.content_hash == content_hash
    ):
        stored_chunks = db.scalar(
            select(func.count())
            .select_from(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
        )
        if stored_chunks == len(chunks):
            logger.info(
                "document.ingest completed document_id=%s status=%s chunks=%s",
                document_id,
                STATUS_UNCHANGED,
                stored_chunks,
                extra={"ingestion_status": STATUS_UNCHANGED},
            )
            return IngestionResult(
                document_id=document_id,
                status=STATUS_UNCHANGED,
                chunk_count=stored_chunks,
                content_hash=content_hash,
            )

    # Embed before touching stored data. A provider failure therefore cannot
    # leave the document row or its existing chunks in a modified state.
    embedded = await embedding_service.embed_chunks(chunks)
    vectors = _validate_embeddings(chunks, embedded)

    status = STATUS_CREATED if existing is None else STATUS_UPDATED
    rows = [
        {
            "document_id": document_id,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
            "embedding": vector,
        }
        for chunk, vector in zip(chunks, vectors)
    ]

    with db.begin_nested():
        document = db.get(Document, document_id, with_for_update=True)
        if document is None:
            if require_existing:
                raise InvalidIngestionInput("document no longer exists")
            document = Document(
                id=document_id,
                filename=filename,
                content_hash=content_hash,
                text=normalized,
            )
            db.add(document)
            db.flush()
        else:
            document.filename = filename
            document.content_hash = content_hash
            document.text = normalized
            # Explicit delete keeps the replacement visible to the same
            # transaction before the new rows are inserted. This removes the
            # old chunk rows and their vectors together with the old embedding.
            db.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_id == document_id
                )
            )

        if rows:
            db.execute(insert(DocumentChunk), rows)

    logger.info(
        "document.ingest completed document_id=%s status=%s chunks=%s "
        "dimensions=%s",
        document_id,
        status,
        len(rows),
        EMBEDDING_DIMENSIONS,
        extra={
            "ingestion_status": status,
            "embedding_dimensions": EMBEDDING_DIMENSIONS,
        },
    )
    return IngestionResult(
        document_id=document_id,
        status=status,
        chunk_count=len(rows),
        content_hash=content_hash,
    )


def _validate_embeddings(
    chunks: list[TextChunk],
    embedded: list[ChunkEmbedding],
) -> list[tuple[float, ...]]:
    """Require one correctly shaped, correctly mapped vector per chunk."""
    if not isinstance(embedded, list) or len(embedded) != len(chunks):
        raise InvalidIngestionInput(
            "embedding service returned the wrong number of results"
        )

    vectors: list[tuple[float, ...]] = []
    for chunk, result in zip(chunks, embedded):
        if not isinstance(result, ChunkEmbedding):
            raise InvalidIngestionInput(
                "embedding service returned an invalid result type"
            )
        if (
            result.document_id != chunk.document_id
            or result.chunk_index != chunk.chunk_index
        ):
            raise InvalidIngestionInput(
                "embedding result does not match its source chunk"
            )
        if len(result.embedding) != EMBEDDING_DIMENSIONS:
            raise EmbeddingDimensionMismatch(
                "embedding dimension does not match the database schema"
            )
        vectors.append(tuple(float(value) for value in result.embedding))

    return vectors


def safe_ingestion_error(exc: BaseException) -> str:
    """Map an internal failure to a short message safe to persist and return.

    Provider messages, stack traces, request URLs, credentials, and database
    exception text are never copied into the document row.
    """
    if isinstance(exc, EmbeddingServiceError):
        return exc.public_detail
    if isinstance(exc, EmbeddingDimensionMismatch):
        return SAFE_DIMENSION_ERROR
    if isinstance(exc, InvalidIngestionInput):
        # Never persist the exception text itself. Only the empty-document
        # condition has a useful, stable public message.
        if "no usable text" in str(exc).lower():
            return "Document contains no usable text."
        return SAFE_GENERIC_INGESTION_ERROR
    if isinstance(exc, SQLAlchemyError):
        return SAFE_DATABASE_INGESTION_ERROR
    return SAFE_GENERIC_INGESTION_ERROR


def _finish_ingestion_job(
    db: Session,
    *,
    document_id: str,
    job_id: str,
    status: str,
    error: str | None,
) -> None:
    """Persist a terminal state only if this job still owns the document."""
    try:
        db.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.ingest_job_id == job_id,
            )
            .values(ingest_status=status, ingest_error=error)
        )
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "document.ingest status_update_failed document_id=%s job_id=%s "
            "error_type=%s",
            document_id,
            job_id,
            type(exc).__name__,
        )


async def run_ingestion_job(
    *,
    document_id: str,
    job_id: str,
    bind: Engine,
    embedding_service: EmbeddingService,
) -> None:
    """Run one claimed ingestion job outside the request-scoped session.

    ``BackgroundTasks`` executes after the request session has been released,
    so the worker creates its own session from the request's engine. It only
    updates rows whose ``ingest_job_id`` still matches, which prevents an older
    worker from overwriting a newer job's state.
    """
    session_factory = sessionmaker(
        bind=bind,
        autoflush=False,
        expire_on_commit=False,
    )
    db = session_factory()
    try:
        started = db.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.ingest_job_id == job_id,
            )
            .values(ingest_status=INGEST_STATUS_PROCESSING, ingest_error=None)
        )
        db.commit()
        if started.rowcount != 1:
            return

        document = db.get(Document, document_id)
        if document is None or document.ingest_job_id != job_id:
            return

        logger.info(
            "document.ingest started document_id=%s job_id=%s",
            document_id,
            job_id,
        )

        try:
            await ingest_document_text(
                db,
                document_id=document_id,
                filename=document.filename,
                text=document.text,
                embedding_service=embedding_service,
                require_existing=True,
            )
            db.commit()
        except Exception as exc:  # noqa: BLE001 - mapped to a safe stored state
            db.rollback()
            logger.error(
                "document.ingest failed document_id=%s job_id=%s error_type=%s",
                document_id,
                job_id,
                type(exc).__name__,
                extra={"ingestion_status": INGEST_STATUS_FAILED},
            )
            _finish_ingestion_job(
                db,
                document_id=document_id,
                job_id=job_id,
                status=INGEST_STATUS_FAILED,
                error=safe_ingestion_error(exc),
            )
            return

        _finish_ingestion_job(
            db,
            document_id=document_id,
            job_id=job_id,
            status=INGEST_STATUS_COMPLETED,
            error=None,
        )
        logger.info(
            "document.ingest completed document_id=%s job_id=%s",
            document_id,
            job_id,
        )
    finally:
        db.close()
