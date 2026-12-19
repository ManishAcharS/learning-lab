"""Offline unit tests for secure similarity retrieval.

These tests never connect to PostgreSQL and never call a real embedding
provider. They validate input handling, the PostgreSQL-only guard, dimension
checks, failure propagation, and the exact SQL strategy (ownership inside the
query, cosine-distance ordering, and limiting). Behavior against real pgvector
is covered separately in ``test_retrieval_postgres.py`` and is skipped unless a
disposable PostgreSQL test URL is configured.
"""

import pytest

from app.ai.retrieval import (
    LEXICAL_WEIGHT,
    MAX_DOCUMENT_ID_LENGTH,
    InvalidRetrievalInput,
    RetrievalBackendUnavailable,
    RetrievalDimensionError,
    _lexical_query,
    retrieve,
)
from embedding_config import EMBEDDING_DIMENSIONS
from embedding_service import EmbeddingProviderError

DOCUMENT_ID = "owned-document"
OTHER_DOCUMENT_ID = "other-document"


def vector_with(leading: float = 1.0) -> tuple[float, ...]:
    """A correctly sized vector with a controllable first component."""
    return (leading, *([0.0] * (EMBEDDING_DIMENSIONS - 1)))


class FakeEmbeddingService:
    """Return a preset query vector, or raise a configured safe error."""

    def __init__(self, vector=None, error=None):
        self.vector = vector if vector is not None else vector_with()
        self.error = error
        self.questions = []

    async def embed_query(self, text):
        self.questions.append(text)
        if self.error is not None:
            raise self.error
        return self.vector


class FakeRow:
    def __init__(self, document_id, chunk_index, text, similarity):
        self.document_id = document_id
        self.chunk_index = chunk_index
        self.text = text
        self.similarity = similarity


class FakeResult:
    def __init__(self, rows):
        self.rows = rows

    def all(self):
        return list(self.rows)


class FakeSession:
    """Capture one statement without pretending to execute pgvector on SQLite."""

    def __init__(self, *, dialect="postgresql", rows=()):
        self.dialect_name = dialect
        self.rows = list(rows)
        self.statement = None
        self.params = None
        self.execute_count = 0

    def get_bind(self):
        return FakeBind(self.dialect_name)

    def execute(self, statement, params):
        self.statement = statement
        self.params = params
        self.execute_count += 1
        return FakeResult(self.rows)


class FakeBind:
    def __init__(self, dialect_name):
        self.dialect = FakeDialect(dialect_name)


class FakeDialect:
    def __init__(self, name):
        self.name = name


def run(coro):
    import asyncio

    return asyncio.run(coro)


def make_retrieval(db, service, *, question="When is launch?", document_ids=None):
    return run(
        retrieve(
            question,
            [DOCUMENT_ID] if document_ids is None else document_ids,
            k=5,
            user_id=7,
            db=db,
            embedding_service=service,
        )
    )


@pytest.mark.parametrize("question", ["", "   ", "\n\t "])
def test_blank_question_is_rejected(question):
    db = FakeSession()
    service = FakeEmbeddingService()

    with pytest.raises(InvalidRetrievalInput):
        make_retrieval(db, service, question=question)

    assert service.questions == []
    assert db.execute_count == 0


@pytest.mark.parametrize("k", [0, -1, True, 1.5, "5"])
def test_invalid_k_is_rejected(k):
    db = FakeSession()
    service = FakeEmbeddingService()

    with pytest.raises(InvalidRetrievalInput):
        run(
            retrieve(
                "question",
                [DOCUMENT_ID],
                k=k,
                user_id=7,
                db=db,
                embedding_service=service,
            )
        )

    assert service.questions == []
    assert db.execute_count == 0


@pytest.mark.parametrize("user_id", [0, -5, True, "7"])
def test_invalid_user_id_is_rejected(user_id):
    db = FakeSession()
    service = FakeEmbeddingService()

    with pytest.raises(InvalidRetrievalInput):
        run(
            retrieve(
                "question",
                [DOCUMENT_ID],
                k=5,
                user_id=user_id,
                db=db,
                embedding_service=service,
            )
        )

    assert service.questions == []
    assert db.execute_count == 0


@pytest.mark.parametrize(
    "document_ids",
    [
        "single-id",
        [""],
        ["   "],
        [123],
        ["x" * (MAX_DOCUMENT_ID_LENGTH + 1)],
    ],
)
def test_invalid_document_ids_are_rejected(document_ids):
    db = FakeSession()
    service = FakeEmbeddingService()

    with pytest.raises(InvalidRetrievalInput):
        make_retrieval(db, service, document_ids=document_ids)

    assert service.questions == []
    assert db.execute_count == 0


def test_empty_document_ids_return_empty_without_provider_or_sql():
    db = FakeSession()
    service = FakeEmbeddingService()

    assert make_retrieval(db, service, document_ids=[]) == []
    assert service.questions == []
    assert db.execute_count == 0


def test_non_postgresql_backend_is_rejected_before_embedding():
    db = FakeSession(dialect="sqlite")
    service = FakeEmbeddingService()

    with pytest.raises(RetrievalBackendUnavailable):
        make_retrieval(db, service)

    assert service.questions == []
    assert db.execute_count == 0


def test_query_embedding_dimension_mismatch_is_rejected():
    db = FakeSession()
    service = FakeEmbeddingService(vector=(1.0, 0.0, 0.0))

    with pytest.raises(RetrievalDimensionError):
        make_retrieval(db, service)

    assert db.execute_count == 0


def test_embedding_provider_failure_propagates_safely():
    db = FakeSession()
    service = FakeEmbeddingService(error=EmbeddingProviderError())

    with pytest.raises(EmbeddingProviderError):
        make_retrieval(db, service)

    assert db.execute_count == 0


def test_question_is_trimmed_before_embedding():
    db = FakeSession()
    service = FakeEmbeddingService()

    make_retrieval(db, service, question="   When is launch?   ")

    assert service.questions == ["When is launch?"]


def test_sql_filters_ownership_before_ordering_and_limiting():
    db = FakeSession()
    service = FakeEmbeddingService()

    make_retrieval(db, service, document_ids=[DOCUMENT_ID, DOCUMENT_ID])

    sql = " ".join(str(db.statement).split())
    assert "FROM document_chunks AS dc" in sql
    assert "JOIN documents AS d ON d.id = dc.document_id" in sql
    assert "WHERE d.user_id = :user_id" in sql
    assert "dc.document_id = ANY(:document_ids)" in sql
    # Ownership must constrain the candidate set before ranking and limiting.
    assert sql.index("d.user_id = :user_id") < sql.index("ORDER BY")
    assert sql.index("ORDER BY") < sql.index("LIMIT :k")
    assert "dc.embedding <=> CAST(:query_embedding AS vector(3072))" in sql

    assert db.params["user_id"] == 7
    assert db.params["k"] == 5
    # Duplicate client IDs are collapsed, never trusted as ownership evidence.
    assert db.params["document_ids"] == [DOCUMENT_ID]
    assert db.params["query_embedding"].startswith("[1,")
    assert db.params["query_embedding"].count(",") == EMBEDDING_DIMENSIONS - 1


def test_rows_map_to_ranked_results_with_similarity_scores():
    db = FakeSession(
        rows=[
            FakeRow(DOCUMENT_ID, 3, "most relevant", 1.0),
            FakeRow(DOCUMENT_ID, 1, "less relevant", 0.70710678118),
        ]
    )
    service = FakeEmbeddingService()

    results = make_retrieval(db, service)

    assert [result.text for result in results] == [
        "most relevant",
        "less relevant",
    ]
    assert results[0].document_id == DOCUMENT_ID
    assert results[0].chunk_index == 3
    assert results[0].similarity == pytest.approx(1.0)
    assert results[1].similarity == pytest.approx(0.70710678118)


def test_no_matching_rows_returns_empty_list():
    db = FakeSession(rows=[])
    service = FakeEmbeddingService()

    assert make_retrieval(db, service) == []


def test_other_users_document_id_is_only_a_filter():
    """The query never filters by document ID without the ownership predicate.

    Even when a caller supplies another user's ID, the same SQL statement
    applies ``documents.user_id`` first, so the database excludes it before
    ordering and limiting. Real cross-user behavior is asserted in the
    PostgreSQL integration test.
    """
    db = FakeSession(rows=[])
    service = FakeEmbeddingService()

    assert make_retrieval(db, service, document_ids=[OTHER_DOCUMENT_ID]) == []

    sql = " ".join(str(db.statement).split())
    assert db.params["document_ids"] == [OTHER_DOCUMENT_ID]
    assert "d.user_id = :user_id" in sql
    assert "AND dc.document_id = ANY(:document_ids)" in sql



def test_hybrid_ranking_adds_bounded_lexical_query_to_owned_candidates():
    db = FakeSession()
    service = FakeEmbeddingService()

    make_retrieval(
        db,
        service,
        question="Which HTTP header carries X-Request-ID?",
    )

    sql = " ".join(str(db.statement).split())
    assert "ts_rank_cd(" in sql
    assert "to_tsvector('english', dc.text)" in sql
    assert "to_tsquery('english', :lexical_query)" in sql
    assert db.params["lexical_weight"] == LEXICAL_WEIGHT == 0.5
    assert db.params["lexical_query"] == "which | http | header | carries | x | request | id"


def test_lexical_query_deduplicates_terms_and_handles_no_terms():
    assert _lexical_query("X-Request-ID x-request-id") == "x | request | id"
    assert _lexical_query("!!! ... ---") == ""
