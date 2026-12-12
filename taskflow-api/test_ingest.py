"""Offline tests for idempotent document ingestion.

The tests use SQLite, where the vector column is stored as JSON, and a fake
Gemini client that returns deterministic 3072-dimensional vectors. No network
request is made.
"""

import asyncio

import pymupdf
import pytest
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.orm import Session, sessionmaker

from app.ai.ingest import (
    EmbeddingDimensionMismatch,
    ingest_document_bytes,
    ingest_document_file,
)
from database import Base
from embedding_config import EMBEDDING_DIMENSIONS
from embedding_service import EmbeddingService
from models import Document, DocumentChunk

DOCUMENT_ID = "ingest-doc-1"
CHUNK_SIZE = 120
OVERLAP = 0


class FakeEmbedding:
    def __init__(self, values):
        self.values = values


class FakeResponse:
    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.truncated = False


class FakeModels:
    """Return one deterministic vector of the configured schema width."""

    def __init__(self, dimension=EMBEDDING_DIMENSIONS):
        self.dimension = dimension
        self.calls = []

    async def embed_content(self, *, model, contents, config=None):
        self.calls.append({"model": model, "contents": list(contents)})
        return FakeResponse(
            [
                FakeEmbedding(
                    [
                        float((index + len(value)) % 29)
                        for index in range(self.dimension)
                    ]
                )
                for value in contents
            ]
        )


class FakeAio:
    def __init__(self, models):
        self.models = models


class FakeClient:
    def __init__(self, models):
        self.aio = FakeAio(models)


def make_service(models):
    return EmbeddingService(
        api_key="test-only-key",
        model="test-embedding-model",
        client=FakeClient(models),
    )


@pytest.fixture
def session(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'ingest.db').as_posix()}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    db = factory()
    try:
        yield db
    finally:
        db.close()
        engine.dispose()


def page_text(number, marker="original"):
    return f"Page{number} {marker} " + ("abcdefghij" * 8)


def five_page_pdf_bytes(markers=None):
    """Build a five-page text PDF with one paragraph per page."""
    markers = markers or ["original"] * 5
    pdf = pymupdf.open()
    try:
        for number, marker in enumerate(markers, start=1):
            page = pdf.new_page()
            page.insert_text(
                (36, 60),
                page_text(number, marker),
                fontsize=8,
            )
        return pdf.tobytes()
    finally:
        pdf.close()


def stored_chunks(db):
    return list(
        db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == DOCUMENT_ID)
            .order_by(DocumentChunk.chunk_index)
        )
    )


def test_five_page_document_ingests_expected_chunks_and_embeddings(session):
    models = FakeModels()
    data = five_page_pdf_bytes()

    result = asyncio.run(
        ingest_document_bytes(
            session,
            document_id=DOCUMENT_ID,
            filename="five-pages.pdf",
            data=data,
            embedding_service=make_service(models),
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP,
        )
    )
    session.commit()

    assert result.status == "created"
    assert result.chunk_count == 5
    assert len(models.calls) == 1

    document = session.get(Document, DOCUMENT_ID)
    chunks = stored_chunks(session)

    assert document is not None
    assert document.filename == "five-pages.pdf"
    assert len(document.content_hash) == 64
    assert len(chunks) == 5
    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2, 3, 4]
    for chunk in chunks:
        assert chunk.text
        assert chunk.embedding is not None
        assert len(chunk.embedding) == EMBEDDING_DIMENSIONS
        assert all(isinstance(value, float) for value in chunk.embedding[:3])


def test_file_ingestion_uses_the_existing_extractor(session, tmp_path):
    models = FakeModels()
    path = tmp_path / "five-pages.pdf"
    path.write_bytes(five_page_pdf_bytes())

    result = asyncio.run(
        ingest_document_file(
            session,
            document_id=DOCUMENT_ID,
            path=path,
            embedding_service=make_service(models),
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP,
        )
    )
    session.commit()

    assert result.status == "created"
    assert result.chunk_count == 5
    assert session.get(Document, DOCUMENT_ID).filename == "five-pages.pdf"


def test_reingesting_unchanged_document_creates_no_duplicates_or_calls(session):
    models = FakeModels()
    service = make_service(models)
    data = five_page_pdf_bytes()

    first = asyncio.run(
        ingest_document_bytes(
            session,
            document_id=DOCUMENT_ID,
            filename="five-pages.pdf",
            data=data,
            embedding_service=service,
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP,
        )
    )
    session.commit()
    original_ids = [chunk.id for chunk in stored_chunks(session)]
    call_count = len(models.calls)

    second = asyncio.run(
        ingest_document_bytes(
            session,
            document_id=DOCUMENT_ID,
            filename="renamed.pdf",
            data=data,
            embedding_service=service,
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP,
        )
    )
    session.commit()

    assert first.status == "created"
    assert second.status == "unchanged"
    assert len(models.calls) == call_count
    assert session.scalar(
        select(func.count()).select_from(DocumentChunk)
    ) == 5
    assert [chunk.id for chunk in stored_chunks(session)] == original_ids
    assert session.get(Document, DOCUMENT_ID).filename == "five-pages.pdf"


def test_changed_content_replaces_all_stored_chunks(session):
    models = FakeModels()
    service = make_service(models)
    first = asyncio.run(
        ingest_document_bytes(
            session,
            document_id=DOCUMENT_ID,
            filename="five-pages.pdf",
            data=five_page_pdf_bytes(),
            embedding_service=service,
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP,
        )
    )
    session.commit()
    assert first.status == "created"
    old_texts = [chunk.text for chunk in stored_chunks(session)]

    changed = five_page_pdf_bytes(
        ["original", "original", "changed-marker", "original", "original"]
    )
    second = asyncio.run(
        ingest_document_bytes(
            session,
            document_id=DOCUMENT_ID,
            filename="five-pages.pdf",
            data=changed,
            embedding_service=service,
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP,
        )
    )
    session.commit()

    chunks = stored_chunks(session)

    assert second.status == "updated"
    assert second.chunk_count == 5
    assert len(chunks) == 5
    assert any("changed-marker" in chunk.text for chunk in chunks)
    assert not any("changed-marker" in value for value in old_texts)
    assert len({chunk.chunk_index for chunk in chunks}) == 5
    assert all(len(chunk.embedding) == EMBEDDING_DIMENSIONS for chunk in chunks)


def test_database_failure_rolls_back_the_chunk_replacement(session):
    models = FakeModels()
    service = make_service(models)
    asyncio.run(
        ingest_document_bytes(
            session,
            document_id=DOCUMENT_ID,
            filename="five-pages.pdf",
            data=five_page_pdf_bytes(),
            embedding_service=service,
            chunk_size=CHUNK_SIZE,
            overlap=OVERLAP,
        )
    )
    session.commit()
    old_texts = [chunk.text for chunk in stored_chunks(session)]

    session.execute(
        text(
            """
            CREATE TRIGGER fail_chunk_insert
            BEFORE INSERT ON document_chunks
            WHEN NEW.chunk_index = 2
            BEGIN
                SELECT RAISE(ABORT, 'forced insert failure');
            END
            """
        )
    )
    session.commit()

    changed = five_page_pdf_bytes(
        ["original", "original", "original", "original", "forced-failure"]
    )
    try:
        with pytest.raises(Exception):
            asyncio.run(
                ingest_document_bytes(
                    session,
                    document_id=DOCUMENT_ID,
                    filename="five-pages.pdf",
                    data=changed,
                    embedding_service=service,
                    chunk_size=CHUNK_SIZE,
                    overlap=OVERLAP,
                )
            )
    finally:
        session.rollback()
        session.execute(text("DROP TRIGGER IF EXISTS fail_chunk_insert"))
        session.commit()

    chunks = stored_chunks(session)
    assert len(chunks) == 5
    assert [chunk.text for chunk in chunks] == old_texts
    assert session.get(Document, DOCUMENT_ID).content_hash != ""


def test_dimension_mismatch_is_rejected_before_writing(session):
    models = FakeModels(dimension=3)

    with pytest.raises(EmbeddingDimensionMismatch):
        asyncio.run(
            ingest_document_bytes(
                session,
                document_id=DOCUMENT_ID,
                filename="five-pages.pdf",
                data=five_page_pdf_bytes(),
                embedding_service=make_service(models),
                chunk_size=CHUNK_SIZE,
                overlap=OVERLAP,
            )
        )

    session.rollback()
    assert session.get(Document, DOCUMENT_ID) is None
    assert stored_chunks(session) == []
