"""Offline API tests for ``POST /search``.

The database is isolated SQLite, so these tests exercise authentication,
request validation, response serialization, and safe error mapping. They do not
pretend SQLite performs vector search: the owned-chunk retrieval call is stubbed
where a successful response is needed, and the real SQLite path is asserted to
return the explicit pgvector-unavailable response. Real PostgreSQL behavior is
covered in ``test_retrieval_postgres.py``.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import main
from app.ai.retrieval import (
    RetrievalBackendUnavailable,
    RetrievedChunk,
)
from database import Base, get_db
from deps import JWT_SECRET_ENV_VAR
from embedding_service import EmbeddingProviderError, get_embedding_service
from models import User
from security import create_access_token, hash_password

TEST_SECRET = (
    "test-only-search-api-secret-never-use-in-production-"
    "with-enough-length-for-hs256-tests"
)
EMAIL = "search-owner@example.com"
PASSWORD = "SuperSecretPassword123!"
DOCUMENT_ID = "search-owned-document"
OTHER_DOCUMENT_ID = "search-other-document"


class FakeEmbeddingService:
    def __init__(self):
        self.questions = []

    async def embed_query(self, text):
        self.questions.append(text)
        raise AssertionError("embedding must not run in these stub tests")


@pytest.fixture(autouse=True)
def configure_jwt_secret(monkeypatch):
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, TEST_SECRET)


@pytest.fixture
def session_factory(tmp_path):
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'search-api.db').as_posix()}",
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
def user(session_factory):
    with session_factory() as session:
        account = User(
            email=EMAIL,
            hashed_password=hash_password(PASSWORD),
        )
        session.add(account)
        session.commit()
        session.refresh(account)
        session.expunge(account)
        return account


@pytest.fixture
def fake_embedding_service():
    service = FakeEmbeddingService()
    main.app.dependency_overrides[get_embedding_service] = lambda: service
    try:
        yield service
    finally:
        main.app.dependency_overrides.pop(get_embedding_service, None)


@pytest.fixture
def client(session_factory, fake_embedding_service):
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


def auth_headers(account):
    return {
        "Authorization": f"Bearer {create_access_token(str(account.id), TEST_SECRET)}"
    }


def search_body(**overrides):
    body = {
        "question": "When is the TaskFlow launch?",
        "document_ids": [DOCUMENT_ID],
        "k": 5,
    }
    body.update(overrides)
    return body


def test_search_requires_authentication(client):
    response = client.post("/search", json=search_body())

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {"detail": "Could not validate credentials"}


@pytest.mark.parametrize("question", ["", "   ", "\n\t "])
def test_empty_or_blank_question_is_rejected(client, user, question):
    response = client.post(
        "/search",
        headers=auth_headers(user),
        json=search_body(question=question),
    )

    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"
    assert response.json()["fields"][0]["field"] == "question"


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k_is_rejected(client, user, k):
    response = client.post(
        "/search",
        headers=auth_headers(user),
        json=search_body(k=k),
    )

    assert response.status_code == 422
    assert response.json()["fields"][0]["field"] == "k"


def test_blank_document_id_is_rejected(client, user):
    response = client.post(
        "/search",
        headers=auth_headers(user),
        json=search_body(document_ids=[""]),
    )

    assert response.status_code == 422
    assert response.json()["fields"][0]["field"] == "document_ids[0]"


def test_sqlite_backend_returns_explicit_pgvector_unavailable(client, user):
    response = client.post(
        "/search",
        headers=auth_headers(user),
        json=search_body(),
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Similarity search requires PostgreSQL with pgvector"
    }


def test_request_schema_has_no_user_id_field():
    from app.api.search import SearchRequest

    assert "user_id" not in SearchRequest.model_fields


def test_response_uses_authenticated_user_and_serializes_results(
    client, user, monkeypatch
):
    """A spoofed body ``user_id`` is ignored; the token owns the query."""
    captured = {}

    async def fake_retrieve(question, document_ids, *, k, user_id, db, embedding_service):
        captured.update(
            {
                "question": question,
                "document_ids": document_ids,
                "k": k,
                "user_id": user_id,
            }
        )
        return [
            RetrievedChunk(
                document_id=DOCUMENT_ID,
                chunk_index=2,
                text="The TaskFlow launch is on December 20.",
                similarity=0.93,
            ),
            RetrievedChunk(
                document_id=DOCUMENT_ID,
                chunk_index=0,
                text="Unrelated background.",
                similarity=0.10,
            ),
        ]

    monkeypatch.setattr("app.api.search.retrieve", fake_retrieve)
    body = search_body(question="  When is the TaskFlow launch?  ")
    body["user_id"] = 999999

    response = client.post("/search", headers=auth_headers(user), json=body)

    assert response.status_code == 200
    assert captured == {
        "question": "When is the TaskFlow launch?",
        "document_ids": [DOCUMENT_ID],
        "k": 5,
        "user_id": user.id,
    }
    payload = response.json()
    assert payload["question"] == "When is the TaskFlow launch?"
    assert [result["text"] for result in payload["results"]] == [
        "The TaskFlow launch is on December 20.",
        "Unrelated background.",
    ]
    assert payload["results"][0] == {
        "text": "The TaskFlow launch is on December 20.",
        "similarity": 0.93,
        "document_id": DOCUMENT_ID,
        "chunk_index": 2,
    }


def test_other_document_ids_are_forwarded_but_never_trusted(
    client, user, monkeypatch
):
    captured = {}

    async def fake_retrieve(question, document_ids, *, k, user_id, db, embedding_service):
        captured["document_ids"] = document_ids
        captured["user_id"] = user_id
        return []

    monkeypatch.setattr("app.api.search.retrieve", fake_retrieve)

    response = client.post(
        "/search",
        headers=auth_headers(user),
        json=search_body(document_ids=[OTHER_DOCUMENT_ID]),
    )

    assert response.status_code == 200
    assert response.json() == {
        "question": "When is the TaskFlow launch?",
        "results": [],
    }
    # The other user's ID is only forwarded as a filter; ownership still comes
    # from the authenticated token, and the retrieval SQL enforces it.
    assert captured == {
        "document_ids": [OTHER_DOCUMENT_ID],
        "user_id": user.id,
    }


def test_empty_document_ids_return_no_results(client, user, monkeypatch):
    async def fake_retrieve(question, document_ids, *, k, user_id, db, embedding_service):
        assert document_ids == []
        return []

    monkeypatch.setattr("app.api.search.retrieve", fake_retrieve)

    response = client.post(
        "/search",
        headers=auth_headers(user),
        json=search_body(document_ids=[]),
    )

    assert response.status_code == 200
    assert response.json()["results"] == []


@pytest.mark.parametrize(
    "error, expected_status, expected_detail",
    [
        (
            EmbeddingProviderError(),
            502,
            "Embedding service unavailable",
        ),
        (
            RetrievalBackendUnavailable(),
            503,
            "Similarity search requires PostgreSQL with pgvector",
        ),
    ],
)
def test_safe_retrieval_failures_are_mapped(
    client, user, monkeypatch, error, expected_status, expected_detail
):
    async def failing_retrieve(
        question, document_ids, *, k, user_id, db, embedding_service
    ):
        raise error

    monkeypatch.setattr("app.api.search.retrieve", failing_retrieve)

    response = client.post(
        "/search",
        headers=auth_headers(user),
        json=search_body(),
    )

    assert response.status_code == expected_status
    assert response.json() == {"detail": expected_detail}
    assert "Traceback" not in response.text
    assert "test-only" not in response.text
