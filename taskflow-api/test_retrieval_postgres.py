"""PostgreSQL + pgvector integration tests for similarity retrieval.

These tests run only when ``TASKFLOW_TEST_POSTGRES_URL`` points at a disposable
PostgreSQL database with the pgvector extension available. They create an
isolated schema, build the real ORM tables (``vector(3072)``), insert real
vectors, and execute the real cosine-distance SQL. The embedding provider is
mocked, so no network request is made.

Without that URL the entire module skips; SQLite is never used as a substitute
for pgvector.
"""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from app.ai.retrieval import retrieve
from database import Base, normalize_database_url
from embedding_config import EMBEDDING_DIMENSIONS
from models import Document, DocumentChunk, User
from security import hash_password

TEST_URL_ENV_VAR = "TASKFLOW_TEST_POSTGRES_URL"
PASSWORD = "IntegrationPassword123!"


def configured_url() -> str:
    return os.getenv(TEST_URL_ENV_VAR, "").strip()


pytestmark = pytest.mark.skipif(
    not configured_url(),
    reason=f"{TEST_URL_ENV_VAR} is not set",
)


def unit_vector(index: int) -> list[float]:
    vector = [0.0] * EMBEDDING_DIMENSIONS
    vector[index] = 1.0
    return vector


def angled_vector() -> list[float]:
    """45 degrees from the query vector: cosine similarity 1/sqrt(2)."""
    vector = [0.0] * EMBEDDING_DIMENSIONS
    vector[0] = 1.0
    vector[1] = 1.0
    return vector


class FixedEmbeddingService:
    """Return one fixed question vector and record the embedded question."""

    def __init__(self, vector):
        self.vector = vector
        self.questions = []

    async def embed_query(self, text):
        self.questions.append(text)
        return self.vector


@pytest.fixture(scope="module")
def pg_engine():
    database_url = normalize_database_url(configured_url())
    parsed = make_url(database_url)
    if parsed.get_backend_name() != "postgresql":
        pytest.skip(f"{TEST_URL_ENV_VAR} is not PostgreSQL")

    admin = create_engine(database_url, pool_pre_ping=True)
    try:
        with admin.connect() as connection:
            available = connection.execute(
                text(
                    "SELECT 1 FROM pg_available_extensions "
                    "WHERE name = 'vector'"
                )
            ).first()
            if available is None:
                pytest.skip("pgvector is not available on this PostgreSQL server")
            try:
                connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                connection.commit()
            except SQLAlchemyError:
                connection.rollback()
                pytest.skip("the test role cannot create the pgvector extension")
    except SQLAlchemyError:
        admin.dispose()
        raise

    schema = f"taskflow_search_{uuid.uuid4().hex[:12]}"
    with admin.connect() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        connection.commit()

    engine = create_engine(
        database_url,
        pool_pre_ping=True,
        connect_args={"options": f"-csearch_path={schema},public"},
    )
    try:
        Base.metadata.create_all(bind=engine)
        yield engine
    finally:
        engine.dispose()
        with admin.connect() as connection:
            connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
            connection.commit()
        admin.dispose()


@pytest.fixture
def pg_data(pg_engine):
    """Create two owners, owned documents, and deterministic chunk vectors."""
    factory = sessionmaker(
        bind=pg_engine,
        autoflush=False,
        expire_on_commit=False,
    )
    suffix = uuid.uuid4().hex[:12]
    with factory() as session:
        owner = User(
            email=f"search-owner-{suffix}@example.com",
            hashed_password=hash_password(PASSWORD),
        )
        other = User(
            email=f"search-other-{suffix}@example.com",
            hashed_password=hash_password(PASSWORD),
        )
        session.add_all([owner, other])
        session.flush()

        fact_document = Document(
            id=f"fact-{suffix}",
            user_id=owner.id,
            filename="launch-notes.txt",
            content_hash="a" * 64,
            text="Launch notes",
            ingest_status="completed",
        )
        empty_document = Document(
            id=f"empty-{suffix}",
            user_id=owner.id,
            filename="empty.txt",
            content_hash="b" * 64,
            text="No chunks stored yet",
            ingest_status="completed",
        )
        other_document = Document(
            id=f"other-{suffix}",
            user_id=other.id,
            filename="private.txt",
            content_hash="c" * 64,
            text="Private notes",
            ingest_status="completed",
        )
        session.add_all([fact_document, empty_document, other_document])
        session.flush()

        session.add_all(
            [
                DocumentChunk(
                    document_id=fact_document.id,
                    chunk_index=0,
                    text="The TaskFlow launch is on December 20.",
                    embedding=unit_vector(0),
                ),
                DocumentChunk(
                    document_id=fact_document.id,
                    chunk_index=1,
                    text="The release checklist is owned by the platform team.",
                    embedding=angled_vector(),
                ),
                DocumentChunk(
                    document_id=fact_document.id,
                    chunk_index=2,
                    text="The cafeteria menu changes on Fridays.",
                    embedding=unit_vector(1),
                ),
                # Same vector as the question, but owned by another user. It
                # must never appear even when its ID is supplied.
                DocumentChunk(
                    document_id=other_document.id,
                    chunk_index=0,
                    text="Another user's identical secret.",
                    embedding=unit_vector(0),
                ),
            ]
        )
        session.commit()
        return {
            "factory": factory,
            "owner_id": owner.id,
            "other_id": other.id,
            "fact_id": fact_document.id,
            "empty_id": empty_document.id,
            "other_document_id": other_document.id,
        }


def run_retrieval(db, service, *, user_id, document_ids, k=5):
    return asyncio.run(
        retrieve(
            "When is the TaskFlow launch?",
            document_ids,
            k=k,
            user_id=user_id,
            db=db,
            embedding_service=service,
        )
    )


def test_known_fact_is_in_the_top_three_and_results_are_ordered(pg_data):
    service = FixedEmbeddingService(unit_vector(0))
    with pg_data["factory"]() as session:
        results = run_retrieval(
            session,
            service,
            user_id=pg_data["owner_id"],
            document_ids=[pg_data["fact_id"]],
        )

    assert len(results) == 3
    assert "TaskFlow launch is on December 20" in results[0].text
    assert any(
        "TaskFlow launch is on December 20" in result.text
        for result in results[:3]
    )
    similarities = [result.similarity for result in results]
    assert similarities == sorted(similarities, reverse=True)
    assert similarities[0] == pytest.approx(1.0)
    assert similarities[1] == pytest.approx(1 / (2**0.5))
    assert similarities[2] == pytest.approx(0.0)


def test_results_include_source_document_and_chunk_index(pg_data):
    service = FixedEmbeddingService(unit_vector(0))
    with pg_data["factory"]() as session:
        results = run_retrieval(
            session,
            service,
            user_id=pg_data["owner_id"],
            document_ids=[pg_data["fact_id"]],
            k=1,
        )

    assert len(results) == 1
    assert results[0].document_id == pg_data["fact_id"]
    assert results[0].chunk_index == 0


def test_owner_retrieves_own_chunks(pg_data):
    service = FixedEmbeddingService(unit_vector(0))
    with pg_data["factory"]() as session:
        results = run_retrieval(
            session,
            service,
            user_id=pg_data["owner_id"],
            document_ids=[pg_data["fact_id"]],
        )

    assert results
    assert all(result.document_id == pg_data["fact_id"] for result in results)


def test_other_users_document_id_returns_no_unauthorized_data(pg_data):
    service = FixedEmbeddingService(unit_vector(0))
    with pg_data["factory"]() as session:
        results = run_retrieval(
            session,
            service,
            user_id=pg_data["owner_id"],
            document_ids=[pg_data["other_document_id"]],
        )

    assert results == []


def test_mixed_owned_and_foreign_ids_exclude_foreign_chunks(pg_data):
    service = FixedEmbeddingService(unit_vector(0))
    with pg_data["factory"]() as session:
        results = run_retrieval(
            session,
            service,
            user_id=pg_data["owner_id"],
            document_ids=[pg_data["fact_id"], pg_data["other_document_id"]],
        )

    assert results
    assert all(result.document_id != pg_data["other_document_id"] for result in results)
    assert all(
        "Another user's identical secret." not in result.text for result in results
    )


def test_other_owner_cannot_retrieve_first_owners_chunks(pg_data):
    service = FixedEmbeddingService(unit_vector(0))
    with pg_data["factory"]() as session:
        results = run_retrieval(
            session,
            service,
            user_id=pg_data["other_id"],
            document_ids=[pg_data["fact_id"]],
        )

    assert results == []


def test_empty_document_ids_returns_empty_without_embedding(pg_data):
    service = FixedEmbeddingService(unit_vector(0))
    with pg_data["factory"]() as session:
        results = run_retrieval(
            session,
            service,
            user_id=pg_data["owner_id"],
            document_ids=[],
        )

    assert results == []
    assert service.questions == []


def test_document_without_chunks_returns_empty(pg_data):
    service = FixedEmbeddingService(unit_vector(0))
    with pg_data["factory"]() as session:
        results = run_retrieval(
            session,
            service,
            user_id=pg_data["owner_id"],
            document_ids=[pg_data["empty_id"]],
        )

    assert results == []


def test_k_limits_the_number_of_results(pg_data):
    service = FixedEmbeddingService(unit_vector(0))
    with pg_data["factory"]() as session:
        results = run_retrieval(
            session,
            service,
            user_id=pg_data["owner_id"],
            document_ids=[pg_data["fact_id"]],
            k=1,
        )

    assert len(results) == 1
    assert "TaskFlow launch" in results[0].text
