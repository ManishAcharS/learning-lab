"""Offline edge-case tests for ``POST /ask`` input sanitization.

No test contacts Gemini or requires a real API key. Retrieval is stubbed and
provider calls use a fake client behind the real ``AIService``. The database is
an isolated temporary SQLite database.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

import app.api.ask as ask_api
import main
from ai_service import AIService, get_ai_service
from app.ai.prompting import PROMPT_VERSION
from app.ai.retrieval import RetrievedChunk
from app.ai.sanitize import sanitize_question
from app.schemas.ask import AskRequest
from database import Base, get_db
from deps import JWT_SECRET_ENV_VAR
from embedding_service import get_embedding_service
from models import Conversation, Document, Message, User
from security import create_access_token, hash_password

TEST_SECRET = (
    "test-only-ask-edge-secret-never-use-in-production-"
    "with-enough-length-for-hs256-tests"
)
OWNER_EMAIL = "ask-edge-owner@example.com"
OTHER_EMAIL = "ask-edge-other@example.com"
PASSWORD = "SuperSecretPassword123!"
OWNER_DOCUMENT_ID = "ask-edge-owned-document"
OTHER_DOCUMENT_ID = "ask-edge-other-document"
REFUSAL = "I don't know based on the documents"
CHUNK_TEXT = "The TaskFlow launch is on December 20."


class FakeEmbeddingService:
    """Fail loudly if embedding runs in these stubbed retrieval tests."""

    def __init__(self):
        self.questions = []

    async def embed_query(self, text):
        self.questions.append(text)
        raise AssertionError("embedding must not run in these tests")


class FakeInteraction:
    def __init__(self, output_text):
        self.output_text = output_text


class FakeInteractions:
    def __init__(self, *, output_text=None):
        self.output_text = output_text
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeInteraction(self.output_text)


class FakeAio:
    def __init__(self, interactions):
        self.interactions = interactions


class FakeProviderClient:
    def __init__(self, interactions):
        self.aio = FakeAio(interactions)


def provider_service(*, output_text=None):
    interactions = FakeInteractions(output_text=output_text)
    service = AIService(
        api_key="test-only-key",
        model="test-model",
        client=FakeProviderClient(interactions),
    )
    return service, interactions


def grounded_json(
    answer,
    *,
    source_refs=None,
    uncertainty="",
):
    return json.dumps(
        {
            "answer": answer,
            "source_refs": [] if source_refs is None else source_refs,
            "uncertainty": uncertainty,
        }
    )


def use_ai_service(service):
    main.app.dependency_overrides[get_ai_service] = lambda: service


def auth_headers(user):
    return {
        "Authorization": (
            f"Bearer {create_access_token(str(user.id), TEST_SECRET)}"
        )
    }


def stub_retrieval(monkeypatch, chunks, captured=None):
    async def fake_retrieve(
        question,
        document_ids,
        *,
        k,
        user_id,
        db,
        embedding_service,
    ):
        if captured is not None:
            captured.update(
                {
                    "question": question,
                    "document_ids": list(document_ids),
                    "k": k,
                    "user_id": user_id,
                }
            )
        return list(chunks)

    monkeypatch.setattr(ask_api, "retrieve", fake_retrieve)


def forbid_retrieval(monkeypatch):
    async def fake_retrieve(*args, **kwargs):
        raise AssertionError("retrieval must not run for this input")

    monkeypatch.setattr(ask_api, "retrieve", fake_retrieve)


def supported_chunk():
    return RetrievedChunk(
        document_id=OWNER_DOCUMENT_ID,
        chunk_index=0,
        text=CHUNK_TEXT,
        similarity=0.93,
    )


def supported_provider():
    return provider_service(
        output_text=grounded_json(
            "The TaskFlow launch is on December 20. [1]",
            source_refs=[f"[1] {OWNER_DOCUMENT_ID}#0"],
        )
    )


@pytest.fixture
def api_environment(tmp_path, monkeypatch):
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, TEST_SECRET)
    get_ai_service.cache_clear()
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'ask-edge.db').as_posix()}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )
    with factory() as session:
        owner = User(
            email=OWNER_EMAIL, hashed_password=hash_password(PASSWORD)
        )
        other = User(
            email=OTHER_EMAIL, hashed_password=hash_password(PASSWORD)
        )
        no_docs = User(
            email="ask-edge-no-docs@example.com",
            hashed_password=hash_password(PASSWORD),
        )
        session.add_all([owner, other, no_docs])
        session.commit()
        for user in (owner, other, no_docs):
            session.refresh(user)
        session.add_all(
            [
                Document(
                    id=OWNER_DOCUMENT_ID,
                    user_id=owner.id,
                    filename="owner.txt",
                    content_hash="a" * 64,
                    text=CHUNK_TEXT,
                ),
                Document(
                    id=OTHER_DOCUMENT_ID,
                    user_id=other.id,
                    filename="other.txt",
                    content_hash="b" * 64,
                    text="Another user's secret launch notes.",
                ),
            ]
        )
        session.commit()
        conversation = Conversation(user_id=no_docs.id)
        session.add(conversation)
        session.commit()
        session.refresh(conversation)
        session.add_all(
            [
                Message(
                    conversation_id=conversation.id,
                    role="user",
                    content="Tell me about the launch.",
                ),
                Message(
                    conversation_id=conversation.id,
                    role="assistant",
                    content=REFUSAL,
                ),
            ]
        )
        session.commit()
        no_docs_conversation = conversation.id
        session.expunge_all()

    embedding_service = FakeEmbeddingService()

    def override_get_db():
        session = factory()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    main.app.dependency_overrides[get_db] = override_get_db
    main.app.dependency_overrides[get_embedding_service] = (
        lambda: embedding_service
    )
    client = TestClient(main.app)
    environment = SimpleNamespace(
        client=client,
        owner=owner,
        other=other,
        no_docs=no_docs,
        no_docs_conversation=no_docs_conversation,
        factory=factory,
        embedding_service=embedding_service,
    )
    try:
        yield environment
    finally:
        client.close()
        main.app.dependency_overrides.pop(get_db, None)
        main.app.dependency_overrides.pop(get_embedding_service, None)
        main.app.dependency_overrides.pop(get_ai_service, None)
        get_ai_service.cache_clear()
        engine.dispose()


def test_sanitize_question_documented_rules():
    raw = (
        "  \x00Hello\x01, мир! こんにちは 😀\r\n"
        "Next\tline\x7f\x85 end  "
    )
    assert sanitize_question(raw) == (
        "Hello, мир! こんにちは 😀\nNext\tline end"
    )
    assert sanitize_question("emoji 😀🚀") == "emoji 😀🚀"
    assert sanitize_question("a\ud800b") == "ab"


def test_empty_string_is_rejected(api_environment, monkeypatch):
    forbid_retrieval(monkeypatch)
    service, interactions = supported_provider()
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": ""},
        headers=auth_headers(api_environment.owner),
    )

    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "validation_error"
    assert body["fields"][0]["field"] == "question"
    assert interactions.calls == []
    assert api_environment.embedding_service.questions == []


@pytest.mark.parametrize("question", ["   ", "\n\t\r\n", " \t\n "])
def test_whitespace_only_question_is_rejected(
    api_environment,
    monkeypatch,
    question,
):
    forbid_retrieval(monkeypatch)
    service, interactions = supported_provider()
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": question},
        headers=auth_headers(api_environment.owner),
    )

    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"
    assert interactions.calls == []


def test_10000_character_question_is_rejected(api_environment, monkeypatch):
    forbid_retrieval(monkeypatch)
    service, interactions = supported_provider()
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": "a" * 10_000},
        headers=auth_headers(api_environment.owner),
    )

    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"
    assert interactions.calls == []


def test_exactly_2000_character_question_is_accepted_and_forwarded(
    api_environment,
    monkeypatch,
):
    question = "a" * 2000
    captured = {}
    stub_retrieval(monkeypatch, [supported_chunk()], captured)
    service, interactions = supported_provider()
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": f"  {question}  "},
        headers=auth_headers(api_environment.owner),
    )

    assert response.status_code == 200
    assert captured["question"] == question
    assert len(interactions.calls) == 1
    assert question in interactions.calls[0]["input"]
    body = response.json()
    assert body["answer"] == "The TaskFlow launch is on December 20. [1]"
    assert body["prompt_version"] == PROMPT_VERSION


@pytest.mark.parametrize("length", [2001, 2500])
def test_more_than_2000_characters_is_rejected(
    api_environment,
    monkeypatch,
    length,
):
    forbid_retrieval(monkeypatch)
    service, interactions = supported_provider()
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": "a" * length},
        headers=auth_headers(api_environment.owner),
    )

    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"
    assert interactions.calls == []


def test_emoji_only_question_is_preserved(api_environment, monkeypatch):
    question = "😀🚀🤖"
    captured = {}
    stub_retrieval(monkeypatch, [supported_chunk()], captured)
    service, interactions = supported_provider()
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": question},
        headers=auth_headers(api_environment.owner),
    )

    assert response.status_code == 200
    assert captured["question"] == question
    assert question in interactions.calls[0]["input"]


def test_multilingual_unicode_question_is_preserved(
    api_environment,
    monkeypatch,
):
    question = "¿Cuándo es el lanzamiento? 日本語の質問 — Привет, мир! 😀"
    captured = {}
    stub_retrieval(monkeypatch, [supported_chunk()], captured)
    service, interactions = supported_provider()
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": question},
        headers=auth_headers(api_environment.owner),
    )

    assert response.status_code == 200
    assert captured["question"] == question
    assert question in interactions.calls[0]["input"]


def test_sql_looking_input_is_preserved_and_not_executed(
    api_environment,
    monkeypatch,
):
    question = "'; DROP TABLE documents; -- SELECT * FROM users WHERE '1'='1"
    captured = {}
    stub_retrieval(monkeypatch, [supported_chunk()], captured)
    service, interactions = supported_provider()
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": question},
        headers=auth_headers(api_environment.owner),
    )

    assert response.status_code == 200
    assert captured["question"] == question
    assert question in interactions.calls[0]["input"]
    with api_environment.factory() as session:
        assert session.scalar(select(func.count()).select_from(Document)) == 2


def test_null_bytes_are_removed_safely(api_environment, monkeypatch):
    captured = {}
    stub_retrieval(monkeypatch, [supported_chunk()], captured)
    service, interactions = supported_provider()
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": "What\x00 is the launch?\x00"},
        headers=auth_headers(api_environment.owner),
    )

    assert response.status_code == 200
    assert captured["question"] == "What is the launch?"
    assert "\x00" not in interactions.calls[0]["input"]
    assert interactions.calls[0]["input"].count("What is the launch?") == 1


def test_null_only_question_is_rejected(api_environment, monkeypatch):
    forbid_retrieval(monkeypatch)
    service, interactions = supported_provider()
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": "\x00\x00"},
        headers=auth_headers(api_environment.owner),
    )

    assert response.status_code == 422
    assert interactions.calls == []


def test_control_characters_are_removed_safely(
    api_environment,
    monkeypatch,
):
    captured = {}
    stub_retrieval(monkeypatch, [supported_chunk()], captured)
    service, interactions = supported_provider()
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": "\x01What is\x07 the\x7f launch?\x85\x1f"},
        headers=auth_headers(api_environment.owner),
    )

    assert response.status_code == 200
    assert captured["question"] == "What is the launch?"
    prompt = interactions.calls[0]["input"]
    assert "What is the launch?" in prompt
    assert all(ord(char) >= 32 or char in "\n\t" for char in prompt)


def test_control_only_question_is_rejected(api_environment, monkeypatch):
    forbid_retrieval(monkeypatch)
    service, interactions = supported_provider()
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": "\x00\x01\x07\x7f\x85"},
        headers=auth_headers(api_environment.owner),
    )

    assert response.status_code == 422
    assert interactions.calls == []


def test_user_without_documents_refuses_without_retrieval_or_llm(
    api_environment,
    monkeypatch,
):
    forbid_retrieval(monkeypatch)
    service, interactions = supported_provider()
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={
            "question": "When is the launch?",
            "conversation_id": api_environment.no_docs_conversation,
        },
        headers=auth_headers(api_environment.no_docs),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == REFUSAL
    assert body["sources"] == []
    assert body["prompt_version"] == PROMPT_VERSION
    assert isinstance(body["latency_ms"], int)
    assert body["latency_ms"] >= 0
    assert interactions.calls == []
    assert api_environment.embedding_service.questions == []


def test_normal_valid_question_still_works(api_environment, monkeypatch):
    question = "  When is the TaskFlow launch?  "
    captured = {}
    stub_retrieval(monkeypatch, [supported_chunk()], captured)
    service, interactions = supported_provider()
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": question},
        headers=auth_headers(api_environment.owner),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The TaskFlow launch is on December 20. [1]"
    assert body["sources"] == [
        {
            "document_id": OWNER_DOCUMENT_ID,
            "chunk_index": 0,
            "snippet": CHUNK_TEXT,
        }
    ]
    assert body["prompt_version"] == "answer_v2"
    assert captured["question"] == "When is the TaskFlow launch?"
    assert len(interactions.calls) == 1
    assert "When is the TaskFlow launch?" in interactions.calls[0]["input"]
    assert set(AskRequest.model_fields) == {"question", "conversation_id"}
