"""Offline endpoint tests for POST /documents/{id}/ingest.

The tests use an isolated temporary SQLite database and a fake Gemini client.
No test makes a network call to the embedding provider. FastAPI's TestClient
runs background tasks deterministically before returning, so each assertion
observes the final persisted job state.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

import main
from app.ai.ingest import (
    INGEST_STATUS_COMPLETED,
    INGEST_STATUS_FAILED,
    INGEST_STATUS_PENDING,
    INGEST_STATUS_PROCESSING,
    content_hash,
)
from database import Base, get_db
from deps import JWT_SECRET_ENV_VAR
from embedding_config import EMBEDDING_DIMENSIONS
from embedding_service import EmbeddingService, get_embedding_service
from models import Document, DocumentChunk, User
from security import create_access_token, hash_password

TEST_SECRET = (
    "test-only-ingestion-api-secret-never-use-in-production-"
    "with-enough-length-for-hs256-tests"
)
OWNER_EMAIL = "ingest-owner@example.com"
OTHER_EMAIL = "ingest-other@example.com"
TEST_PASSWORD = "SuperSecretPassword123!"
DOCUMENT_ID = "ingest-api-document"
LONG_TEXT = ("TaskFlow ingestion paragraph. " * 120).strip()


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


def make_service(models):
    return EmbeddingService(
        api_key="test-only-key",
        model="test-embedding-model",
        client=FakeClient(models),
    )


@pytest.fixture(autouse=True)
def configure_jwt_secret(monkeypatch):
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, TEST_SECRET)


@pytest.fixture
def session_factory(tmp_path):
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'document-ingestion-api.db').as_posix()}",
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
    status=INGEST_STATUS_PENDING,
    job_id=None,
):
    with session_factory() as session:
        document = Document(
            id=document_id,
            user_id=user.id,
            filename="notes.txt",
            content_hash=content_hash(text),
            text=text,
            ingest_status=status,
            ingest_job_id=job_id,
        )
        session.add(document)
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
        return list(
            session.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_index)
            )
        )


@pytest.fixture
def fake_service():
    models = FakeModels()
    service = make_service(models)
    main.app.dependency_overrides[get_embedding_service] = lambda: service
    try:
        yield models
    finally:
        main.app.dependency_overrides.pop(get_embedding_service, None)


def ingest_url(document_id=DOCUMENT_ID):
    return f"/documents/{document_id}/ingest"


def test_successful_request_returns_202_and_job_id(
    client, users, session_factory, fake_service
):
    owner, _ = users
    add_document(session_factory, owner)

    response = client.post(ingest_url(), headers=auth_headers(owner))

    assert response.status_code == 202
    body = response.json()
    assert body["document_id"] == DOCUMENT_ID
    assert body["job_id"]
    assert body["status"] == INGEST_STATUS_PENDING
    assert body["error"] is None


def test_background_execution_completes_and_stores_chunks(
    client, users, session_factory, fake_service
):
    owner, _ = users
    add_document(session_factory, owner)

    response = client.post(ingest_url(), headers=auth_headers(owner))
    job_id = response.json()["job_id"]

    document = stored_document(session_factory)
    chunks = stored_chunks(session_factory)

    assert document.ingest_status == INGEST_STATUS_COMPLETED
    assert document.ingest_job_id == job_id
    assert document.ingest_error is None
    assert len(chunks) > 1
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.text for chunk in chunks)
    assert all(len(chunk.embedding) == EMBEDDING_DIMENSIONS for chunk in chunks)
    assert len(fake_service.calls) >= 1


def test_empty_document_records_safe_failure(
    client, users, session_factory, fake_service
):
    owner, _ = users
    add_document(session_factory, owner, text=" \n\t ")

    response = client.post(ingest_url(), headers=auth_headers(owner))

    assert response.status_code == 202
    document = stored_document(session_factory)
    assert document.ingest_status == INGEST_STATUS_FAILED
    assert document.ingest_error == "Document contains no usable text."
    assert stored_chunks(session_factory) == []
    assert fake_service.calls == []


def test_provider_failure_marks_ingest_failed_without_secret_leak(
    client, users, session_factory
):
    owner, _ = users
    add_document(session_factory, owner)
    models = FakeModels(
        error=RuntimeError(
            "provider exploded api_key=super-secret-value\nTraceback: internal"
        )
    )
    service = make_service(models)
    main.app.dependency_overrides[get_embedding_service] = lambda: service

    try:
        response = client.post(ingest_url(), headers=auth_headers(owner))
    finally:
        main.app.dependency_overrides.pop(get_embedding_service, None)

    assert response.status_code == 202
    document = stored_document(session_factory)
    assert document.ingest_status == INGEST_STATUS_FAILED
    assert document.ingest_error == "Document ingestion failed."
    assert "super-secret-value" not in response.text
    assert "super-secret-value" not in (document.ingest_error or "")
    assert "Traceback" not in (document.ingest_error or "")
    assert stored_chunks(session_factory) == []


def test_unauthenticated_request_is_rejected(
    client, users, session_factory, fake_service
):
    owner, _ = users
    add_document(session_factory, owner)

    response = client.post(ingest_url())

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {"detail": "Could not validate credentials"}
    assert stored_document(session_factory).ingest_status == INGEST_STATUS_PENDING


def test_unauthorized_owner_is_rejected(
    client, users, session_factory, fake_service
):
    owner, other = users
    add_document(session_factory, owner)

    response = client.post(ingest_url(), headers=auth_headers(other))

    assert response.status_code == 403
    assert response.json() == {
        "detail": "Not authorized to access this document"
    }
    document = stored_document(session_factory)
    assert document.ingest_status == INGEST_STATUS_PENDING
    assert document.ingest_job_id is None
    assert fake_service.calls == []


def test_missing_document_returns_404(client, users, fake_service):
    owner, _ = users

    response = client.post(ingest_url("missing-document"), headers=auth_headers(owner))

    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found"}


def test_duplicate_in_flight_request_returns_existing_job(
    client, users, session_factory, fake_service
):
    owner, _ = users
    add_document(
        session_factory,
        owner,
        status=INGEST_STATUS_PROCESSING,
        job_id="already-running-job",
    )

    response = client.post(ingest_url(), headers=auth_headers(owner))

    assert response.status_code == 202
    assert response.json()["job_id"] == "already-running-job"
    assert response.json()["status"] == INGEST_STATUS_PROCESSING
    assert fake_service.calls == []
    assert stored_document(session_factory).ingest_job_id == "already-running-job"


def test_sequential_reingestion_does_not_duplicate_chunks(
    client, users, session_factory, fake_service
):
    owner, _ = users
    add_document(session_factory, owner)

    first = client.post(ingest_url(), headers=auth_headers(owner))
    assert first.status_code == 202
    first_chunks = stored_chunks(session_factory)
    first_ids = [chunk.id for chunk in first_chunks]
    call_count = len(fake_service.calls)

    second = client.post(ingest_url(), headers=auth_headers(owner))
    assert second.status_code == 202
    assert second.json()["job_id"] != first.json()["job_id"]
    assert len(fake_service.calls) == call_count

    second_chunks = stored_chunks(session_factory)
    assert len(second_chunks) == len(first_chunks)
    assert [chunk.id for chunk in second_chunks] == first_ids
    assert stored_document(session_factory).ingest_status == INGEST_STATUS_COMPLETED
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(DocumentChunk)) == len(
            first_chunks
        )


def test_upload_then_ingest_round_trip(
    client, users, session_factory, fake_service
):
    owner, _ = users
    headers = auth_headers(owner)
    upload = client.post(
        "/documents/upload",
        headers=headers,
        files={"file": ("notes.txt", LONG_TEXT.encode(), "text/plain")},
    )

    assert upload.status_code == 200
    document_id = upload.json()["id"]
    stored = stored_document(session_factory, document_id)
    assert stored is not None
    assert stored.user_id == owner.id
    assert stored.ingest_status == INGEST_STATUS_PENDING

    response = client.post(ingest_url(document_id), headers=headers)

    assert response.status_code == 202
    assert stored_document(session_factory, document_id).ingest_status == (
        INGEST_STATUS_COMPLETED
    )
    assert stored_chunks(session_factory, document_id)
