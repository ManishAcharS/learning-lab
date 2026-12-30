"""Offline lifecycle tests for document delete and reindex.

All tests use an isolated temporary SQLite database and fake embedding
providers. No test contacts Gemini or a real PostgreSQL server. The SQLite
vector column is JSON, so tests assert stored vectors, chunk rows, ownership,
rollback, and citation safety without pretending SQLite performs pgvector
similarity search.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

import main
from ai_service import AIService, get_ai_service
from app.ai.ingest import (
    INGEST_STATUS_COMPLETED,
    INGEST_STATUS_PENDING,
    content_hash,
    run_ingestion_job,
)
from app.ai.retrieval import RETRIEVAL_SQL, existing_owned_document_ids
from database import Base, get_db
from deps import JWT_SECRET_ENV_VAR
from embedding_config import EMBEDDING_DIMENSIONS
from embedding_service import (
    ChunkEmbedding,
    EmbeddingProviderError,
    EmbeddingService,
    get_embedding_service,
)
from models import Document, DocumentChunk, User
from security import create_access_token, hash_password

TEST_SECRET = (
    "test-only-document-lifecycle-secret-never-use-in-production-"
    "with-enough-length-for-hs256-tests"
)
OWNER_EMAIL = "lifecycle-owner@example.com"
OTHER_EMAIL = "lifecycle-other@example.com"
TEST_PASSWORD = "SuperSecretPassword123!"
DOCUMENT_ID = "lifecycle-document"
OTHER_DOCUMENT_ID = "lifecycle-other-document"
LONG_TEXT = ("TaskFlow lifecycle paragraph. " * 120).strip()


class FakeEmbedding:
    def __init__(self, values):
        self.values = values


class FakeResponse:
    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.truncated = False


class FakeModels:
    """Return deterministic vectors, or raise a configured provider failure."""

    def __init__(self, *, error=None, dimension=EMBEDDING_DIMENSIONS):
        self.error = error
        self.dimension = dimension
        self.calls = []

    async def embed_content(self, *, model, contents, config=None):
        self.calls.append({"model": model, "contents": list(contents)})
        if self.error is not None:
            raise self.error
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


def make_embedding_service(models):
    return EmbeddingService(
        api_key="test-only-key",
        model="test-embedding-model",
        client=FakeClient(models),
    )


def vector_with(value: float = 1.0) -> list[float]:
    vector = [0.0] * EMBEDDING_DIMENSIONS
    vector[0] = value
    return vector


@pytest.fixture(autouse=True)
def configure_jwt_secret(monkeypatch):
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, TEST_SECRET)


@pytest.fixture
def session_factory(tmp_path):
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'document-lifecycle.db').as_posix()}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )
    try:
        yield factory
    finally:
        engine.dispose()


@pytest.fixture
def client(session_factory):
    def override_get_db():
        session = session_factory()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    main.app.dependency_overrides[get_db] = override_get_db
    test_client = TestClient(main.app)
    try:
        yield test_client
    finally:
        test_client.close()
        main.app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def users(session_factory):
    with session_factory() as session:
        owner = User(
            email=OWNER_EMAIL,
            hashed_password=hash_password(TEST_PASSWORD),
        )
        other = User(
            email=OTHER_EMAIL,
            hashed_password=hash_password(TEST_PASSWORD),
        )
        session.add_all([owner, other])
        session.commit()
        session.refresh(owner)
        session.refresh(other)
        session.expunge(owner)
        session.expunge(other)
        return owner, other


def auth_headers(user):
    token = create_access_token(str(user.id), TEST_SECRET)
    return {"Authorization": f"Bearer {token}"}


def add_document(
    session_factory,
    user,
    *,
    document_id=DOCUMENT_ID,
    text=LONG_TEXT,
    status=INGEST_STATUS_COMPLETED,
    job_id=None,
    filename="notes.txt",
):
    with session_factory() as session:
        document = Document(
            id=document_id,
            user_id=user.id,
            filename=filename,
            content_hash=content_hash(text),
            text=text,
            ingest_status=status,
            ingest_job_id=job_id,
        )
        session.add(document)
        session.commit()


def add_chunks(
    session_factory,
    document_id=DOCUMENT_ID,
    *,
    count=2,
    marker="old",
):
    with session_factory() as session:
        for index in range(count):
            session.add(
                DocumentChunk(
                    document_id=document_id,
                    chunk_index=index,
                    text=f"{marker} chunk {index}",
                    embedding=vector_with(float(index + 1)),
                )
            )
        session.commit()


def stored_document(session_factory, document_id=DOCUMENT_ID):
    with session_factory() as session:
        document = session.get(Document, document_id)
        if document is None:
            return None
        session.expunge(document)
        return document


def stored_chunks(session_factory, document_id=DOCUMENT_ID):
    with session_factory() as session:
        chunks = list(
            session.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_index)
            )
        )
        for chunk in chunks:
            session.expunge(chunk)
        return chunks


def override_embedding_service(service):
    main.app.dependency_overrides[get_embedding_service] = lambda: service


def clear_embedding_service_override():
    main.app.dependency_overrides.pop(get_embedding_service, None)


@pytest.fixture
def fake_service():
    models = FakeModels()
    service = make_embedding_service(models)
    override_embedding_service(service)
    try:
        yield models
    finally:
        clear_embedding_service_override()


def test_delete_removes_document_chunks_and_vectors(
    client, users, session_factory, fake_service
):
    owner, _ = users
    add_document(session_factory, owner)
    add_chunks(session_factory, DOCUMENT_ID, count=3)

    response = client.delete(
        f"/documents/{DOCUMENT_ID}",
        headers=auth_headers(owner),
    )

    assert response.status_code == 204
    assert response.content == b""
    assert stored_document(session_factory, DOCUMENT_ID) is None
    assert stored_chunks(session_factory, DOCUMENT_ID) == []
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(DocumentChunk)) == 0


def test_delete_is_owner_only_and_missing_foreign_return_404(
    client, users, session_factory, fake_service
):
    owner, other = users
    add_document(session_factory, owner)

    foreign = client.delete(
        f"/documents/{DOCUMENT_ID}",
        headers=auth_headers(other),
    )
    missing = client.delete(
        "/documents/does-not-exist",
        headers=auth_headers(owner),
    )

    assert foreign.status_code == 404
    assert foreign.json() == {"detail": "Document not found"}
    assert missing.status_code == 404
    assert missing.json() == {"detail": "Document not found"}
    assert stored_document(session_factory, DOCUMENT_ID) is not None


def test_delete_requires_authentication(client, users, session_factory):
    owner, _ = users
    add_document(session_factory, owner)

    response = client.delete(f"/documents/{DOCUMENT_ID}")

    assert response.status_code == 401
    assert stored_document(session_factory, DOCUMENT_ID) is not None


def test_reindex_replaces_old_chunks_without_duplicates_and_preserves_document(
    client, users, session_factory, fake_service
):
    owner, _ = users
    add_document(
        session_factory,
        owner,
        status=INGEST_STATUS_PENDING,
        filename="preserved-name.txt",
    )
    add_chunks(session_factory, DOCUMENT_ID, count=2, marker="stale")
    old_ids = [chunk.id for chunk in stored_chunks(session_factory)]
    before = stored_document(session_factory)

    response = client.post(
        f"/documents/{DOCUMENT_ID}/reindex",
        headers=auth_headers(owner),
    )

    assert response.status_code == 200
    body = response.json()
    chunks = stored_chunks(session_factory)
    document = stored_document(session_factory)
    assert body["document_id"] == DOCUMENT_ID
    assert body["status"] == "updated"
    assert body["chunk_count"] == len(chunks) > 1
    assert body["content_hash"] == content_hash(LONG_TEXT)
    assert body["embedding_dimensions"] == EMBEDDING_DIMENSIONS
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(
        "lifecycle" in chunk.text.lower() and "stale" not in chunk.text
        for chunk in chunks
    )
    assert all(chunk.id not in old_ids for chunk in chunks)
    assert all(len(chunk.embedding) == EMBEDDING_DIMENSIONS for chunk in chunks)
    assert document is not None
    assert document.id == before.id
    assert document.user_id == owner.id
    assert document.filename == "preserved-name.txt"
    assert document.ingest_status == INGEST_STATUS_COMPLETED
    assert document.ingest_error is None
    assert len(fake_service.calls) >= 1

    # Reindexing again is also a full replacement, not an idempotent no-op,
    # even though the embedding service may reuse cached vectors.
    first_ids = [chunk.id for chunk in chunks]
    second = client.post(
        f"/documents/{DOCUMENT_ID}/reindex",
        headers=auth_headers(owner),
    )
    assert second.status_code == 200
    second_chunks = stored_chunks(session_factory)
    assert second.json()["chunk_count"] == len(second_chunks)
    assert [chunk.id for chunk in second_chunks] != first_ids
    assert [chunk.chunk_index for chunk in second_chunks] == list(
        range(len(second_chunks))
    )


def test_reindex_is_owner_only_and_missing_foreign_return_404(
    client, users, session_factory, fake_service
):
    owner, other = users
    add_document(session_factory, owner)
    add_chunks(session_factory, DOCUMENT_ID)

    foreign = client.post(
        f"/documents/{DOCUMENT_ID}/reindex",
        headers=auth_headers(other),
    )
    missing = client.post(
        "/documents/does-not-exist/reindex",
        headers=auth_headers(owner),
    )

    assert foreign.status_code == 404
    assert foreign.json() == {"detail": "Document not found"}
    assert missing.status_code == 404
    assert missing.json() == {"detail": "Document not found"}
    assert len(stored_chunks(session_factory)) == 2
    assert fake_service.calls == []


def test_reindex_requires_authentication(client, users, session_factory, fake_service):
    owner, _ = users
    add_document(session_factory, owner)

    response = client.post(f"/documents/{DOCUMENT_ID}/reindex")

    assert response.status_code == 401
    assert fake_service.calls == []


def test_failed_reindex_rolls_back_and_keeps_original_chunks(
    client, users, session_factory
):
    owner, _ = users
    add_document(session_factory, owner)
    add_chunks(session_factory, DOCUMENT_ID, count=2, marker="original")
    before_document = stored_document(session_factory)
    before_chunks = stored_chunks(session_factory)
    before_ids = [chunk.id for chunk in before_chunks]
    before_texts = [chunk.text for chunk in before_chunks]
    before_vectors = [chunk.embedding for chunk in before_chunks]

    models = FakeModels(error=EmbeddingProviderError("provider unavailable"))
    override_embedding_service(make_embedding_service(models))
    try:
        response = client.post(
            f"/documents/{DOCUMENT_ID}/reindex",
            headers=auth_headers(owner),
        )
    finally:
        clear_embedding_service_override()

    assert response.status_code == 502
    assert "provider unavailable" not in response.text
    after_chunks = stored_chunks(session_factory)
    after_document = stored_document(session_factory)
    assert [chunk.id for chunk in after_chunks] == before_ids
    assert [chunk.text for chunk in after_chunks] == before_texts
    assert [chunk.embedding for chunk in after_chunks] == before_vectors
    assert after_document.ingest_status == before_document.ingest_status
    assert after_document.content_hash == before_document.content_hash


def test_deleted_document_is_excluded_from_owner_lookup_and_retrieval(
    client, users, session_factory, fake_service
):
    # Retrieval joins the live documents row and applies ownership in SQL, so
    # after the document/chunk rows are deleted no chunk can match the query.
    sql = " ".join(RETRIEVAL_SQL.split())
    assert "JOIN documents AS d ON d.id = dc.document_id" in sql
    assert "d.user_id = :user_id" in sql
    assert "dc.document_id = ANY(:document_ids)" in sql

    owner, other = users
    add_document(session_factory, owner)
    add_chunks(session_factory, DOCUMENT_ID)
    add_document(
        session_factory,
        other,
        document_id=OTHER_DOCUMENT_ID,
        text="Other user's text",
    )
    add_chunks(session_factory, OTHER_DOCUMENT_ID, count=1)

    with session_factory() as session:
        assert existing_owned_document_ids(
            session,
            user_id=owner.id,
            document_ids=[DOCUMENT_ID, OTHER_DOCUMENT_ID],
        ) == {DOCUMENT_ID}

    response = client.delete(
        f"/documents/{DOCUMENT_ID}",
        headers=auth_headers(owner),
    )
    assert response.status_code == 204

    with session_factory() as session:
        assert existing_owned_document_ids(
            session,
            user_id=owner.id,
            document_ids=[DOCUMENT_ID, OTHER_DOCUMENT_ID],
        ) == set()
        assert existing_owned_document_ids(
            session,
            user_id=owner.id,
            document_ids=[OTHER_DOCUMENT_ID],
        ) == set()
        assert session.scalar(
            select(func.count())
            .select_from(DocumentChunk)
            .where(DocumentChunk.document_id == DOCUMENT_ID)
        ) == 0
        assert session.scalar(
            select(func.count())
            .select_from(DocumentChunk)
            .where(DocumentChunk.document_id == OTHER_DOCUMENT_ID)
        ) == 1


def test_concurrent_delete_during_worker_does_not_recreate_document(session_factory):
    """A worker that loses the race with delete leaves no resurrected row."""
    with session_factory() as session:
        owner = User(
            email="worker-race@example.com",
            hashed_password=hash_password(TEST_PASSWORD),
        )
        session.add(owner)
        session.commit()
        session.refresh(owner)
        owner_id = owner.id
        session.add(
            Document(
                id=DOCUMENT_ID,
                user_id=owner_id,
                filename="race.txt",
                content_hash=content_hash(LONG_TEXT),
                text=LONG_TEXT,
                ingest_status="pending",
                ingest_job_id="race-job",
            )
        )
        session.commit()

    class DeletingEmbeddingService:
        async def embed_chunks(self, chunks):
            with session_factory() as session:
                document = session.get(Document, DOCUMENT_ID)
                if document is not None:
                    session.delete(document)
                    session.commit()
            return [
                ChunkEmbedding(
                    document_id=chunk.document_id,
                    chunk_index=chunk.chunk_index,
                    embedding=tuple(vector_with(1.0)),
                )
                for chunk in chunks
            ]

    asyncio.run(
        run_ingestion_job(
            document_id=DOCUMENT_ID,
            job_id="race-job",
            bind=session_factory.kw["bind"],
            embedding_service=DeletingEmbeddingService(),
        )
    )

    assert stored_document(session_factory, DOCUMENT_ID) is None
    assert stored_chunks(session_factory, DOCUMENT_ID) == []


def test_ask_citations_drop_document_deleted_during_generation(
    client, users, session_factory, monkeypatch
):
    from app.api import ask as ask_api
    from app.ai.retrieval import RetrievedChunk

    owner, _ = users
    add_document(session_factory, owner)
    chunk = RetrievedChunk(
        document_id=DOCUMENT_ID,
        chunk_index=0,
        text="The TaskFlow launch is on December 20.",
        similarity=0.95,
    )

    async def deleting_retrieve(*args, **kwargs):
        # Simulate another request committing the delete after retrieval.
        with session_factory() as session:
            document = session.get(Document, DOCUMENT_ID)
            if document is not None:
                session.delete(document)
                session.commit()
        return [chunk]

    class FakeInteraction:
        output_text = (
            '{"answer":"The launch is December 20. [1]",'
            '"source_refs":["[1] ' + DOCUMENT_ID + '#0"],"uncertainty":""}'
        )

    class FakeInteractions:
        async def create(self, **kwargs):
            return FakeInteraction()

    class FakeAio:
        interactions = FakeInteractions()

    class FakeClient:
        aio = FakeAio()

    service = AIService(
        api_key="test-only-key",
        model="test-model",
        client=FakeClient(),
    )
    monkeypatch.setattr(ask_api, "retrieve", deleting_retrieve)
    main.app.dependency_overrides[get_ai_service] = lambda: service
    try:
        response = client.post(
            "/ask",
            headers=auth_headers(owner),
            json={"question": "When is the TaskFlow launch?"},
        )
    finally:
        main.app.dependency_overrides.pop(get_ai_service, None)

    assert response.status_code == 200
    body = response.json()
    assert body["sources"] == []
    assert body["answer"] == "I don't know based on the documents"
    assert DOCUMENT_ID not in response.text
