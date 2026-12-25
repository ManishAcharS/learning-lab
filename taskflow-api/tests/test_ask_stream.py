"""Offline API tests for ``POST /ask/stream`` server-sent events.

No test contacts Gemini or requires a real API key. The configured
``AIService`` uses a fake Interactions client that yields realistic streaming
event objects, retrieval is stubbed where needed, and each test uses an
isolated temporary SQLite database and an async httpx2 test client.
"""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from types import SimpleNamespace

import httpx2
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

import app.api.ask_stream as ask_stream_api
import main
from ai_service import AIService, get_ai_service
from app.ai.retrieval import RetrievedChunk
from app.ai.safety import SAFE_RESPONSE_DETAIL
from app.ai.usage import LLM_PRICING_ENV_VAR
from app.models.llm_call import LlmCall
from database import Base, get_db
from deps import JWT_SECRET_ENV_VAR
from embedding_service import get_embedding_service
from models import Conversation, Document, Message, User
from security import create_access_token, hash_password

TEST_SECRET = (
    "test-only-ask-stream-secret-never-use-in-production-"
    "with-enough-length-for-hs256-tests"
)
OWNER_EMAIL = "stream-owner@example.com"
OTHER_EMAIL = "stream-other@example.com"
PASSWORD = "SuperSecretPassword123!"
OWNER_DOCUMENT_ID = "stream-owned-document"
OTHER_DOCUMENT_ID = "stream-other-document"
REFUSAL = "I don't know based on the documents"
CHUNK_TEXT = "The TaskFlow launch is on December 20."
PRICING = {
    "test-model": {
        "input_price_per_million": "1.0",
        "output_price_per_million": "2.0",
        "currency": "USD",
    }
}


class FakeEmbeddingService:
    async def embed_query(self, text):
        raise AssertionError("embedding must not run in these tests")


class FakeInteraction:
    """Non-streaming interaction used by the follow-up query rewriter."""

    def __init__(self, output_text):
        self.output_text = output_text


def text_event(text: str):
    return SimpleNamespace(
        event_type="step.delta",
        delta=SimpleNamespace(type="text", text=text),
    )


def completed_event(usage=None, status="completed"):
    interaction = SimpleNamespace(status=status)
    if usage is not None:
        interaction.usage = usage
    return SimpleNamespace(
        event_type="interaction.completed",
        interaction=interaction,
    )


class FakeEventStream:
    """Async provider stream with observable cleanup."""

    def __init__(self, events=(), *, error=None):
        self.events = list(events)
        self.error = error
        self.closed = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.events:
            item = self.events.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        if self.error is not None:
            error = self.error
            self.error = None
            raise error
        raise StopAsyncIteration

    async def aclose(self):
        self.closed += 1


class BlockingEventStream(FakeEventStream):
    """Yield one token, then wait until the request task is cancelled."""

    def __init__(self, first_event):
        super().__init__([first_event])
        self.started_waiting = asyncio.Event()
        self.gate = asyncio.Event()

    async def __anext__(self):
        if self.events:
            return self.events.pop(0)
        self.started_waiting.set()
        await self.gate.wait()
        raise StopAsyncIteration


class FakeInteractions:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.outputs:
            raise AssertionError("fake provider has no remaining outputs")
        item = self.outputs.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeAio:
    def __init__(self, interactions):
        self.interactions = interactions


class FakeProviderClient:
    def __init__(self, interactions):
        self.aio = FakeAio(interactions)


def provider_service(*outputs):
    interactions = FakeInteractions(outputs)
    service = AIService(
        api_key="test-only-key",
        model="test-model",
        client=FakeProviderClient(interactions),
    )
    return service, interactions


def grounded_json(answer):
    return json.dumps(
        {
            "answer": answer,
            "source_refs": [],
            "uncertainty": "",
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
            captured.append(
                {
                    "question": question,
                    "document_ids": list(document_ids),
                    "k": k,
                    "user_id": user_id,
                }
            )
        return list(chunks)

    monkeypatch.setattr(ask_stream_api, "retrieve", fake_retrieve)


def sample_chunk(document_id=OWNER_DOCUMENT_ID, chunk_index=0, text=CHUNK_TEXT):
    return RetrievedChunk(
        document_id=document_id,
        chunk_index=chunk_index,
        text=text,
        similarity=0.93,
    )


def parse_sse(body: str):
    """Parse the response body into ``[(event_name, data), ...]``."""
    events = []
    for block in body.split("\n\n"):
        if not block.strip():
            continue
        lines = block.splitlines()
        event_name = None
        data_line = None
        for line in lines:
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                data_line = line[len("data: ") :]
        assert event_name is not None
        assert data_line is not None
        events.append((event_name, json.loads(data_line)))
    return events


@pytest.fixture
def api_environment(tmp_path, monkeypatch):
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, TEST_SECRET)
    monkeypatch.delenv(LLM_PRICING_ENV_VAR, raising=False)
    monkeypatch.delenv("TASKFLOW_SAFETY_CANARIES", raising=False)
    get_ai_service.cache_clear()
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'ask-stream.db').as_posix()}",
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
            email=OWNER_EMAIL,
            hashed_password=hash_password(PASSWORD),
        )
        other = User(
            email=OTHER_EMAIL,
            hashed_password=hash_password(PASSWORD),
        )
        session.add_all([owner, other])
        session.commit()
        session.refresh(owner)
        session.refresh(other)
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
    environment = SimpleNamespace(
        owner=owner,
        other=other,
        factory=factory,
        embedding_service=embedding_service,
    )
    try:
        yield environment
    finally:
        main.app.dependency_overrides.pop(get_db, None)
        main.app.dependency_overrides.pop(get_embedding_service, None)
        main.app.dependency_overrides.pop(get_ai_service, None)
        get_ai_service.cache_clear()
        engine.dispose()


async def post_stream(
    environment,
    payload,
    *,
    user=None,
):
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=main.app),
        base_url="http://test",
    ) as client:
        headers = auth_headers(environment.owner if user is None else user)
        return await client.post(
            "/ask/stream",
            json=payload,
            headers=headers,
        )


def stored_messages(environment):
    with environment.factory() as session:
        return list(
            session.execute(
                select(Message)
                .order_by(Message.conversation_id, Message.id)
            ).scalars()
        )


def stored_conversations(environment):
    with environment.factory() as session:
        return list(
            session.scalars(
                select(Conversation).order_by(Conversation.id)
            ).all()
        )


def llm_call_rows(environment):
    with environment.factory() as session:
        return list(
            session.scalars(select(LlmCall).order_by(LlmCall.id)).all()
        )


def test_stream_emits_tokens_then_sources_then_done_and_persists_turn(
    api_environment,
    monkeypatch,
):
    stub_retrieval(monkeypatch, [sample_chunk()])
    usage = SimpleNamespace(
        total_input_tokens=12,
        total_output_tokens=7,
        total_tokens=19,
    )
    stream = FakeEventStream(
        [
            text_event("The TaskFlow "),
            text_event("launch is on December 20. [1]"),
            completed_event(usage=usage),
        ]
    )
    service, interactions = provider_service(stream)
    use_ai_service(service)

    response = asyncio.run(
        post_stream(
            api_environment,
            {"question": "When is the TaskFlow launch?"},
        )
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    events = parse_sse(response.text)
    assert [name for name, _ in events] == [
        "token",
        "token",
        "token",
        "sources",
        "done",
    ]
    assert events[0][1] == {"text": "The TaskFlow "}
    streamed = "".join(
        data["text"] for name, data in events if name == "token"
    )
    assert streamed == "The TaskFlow launch is on December 20. [1]"
    assert events[3][1] == {
        "sources": [
            {
                "document_id": OWNER_DOCUMENT_ID,
                "chunk_index": 0,
                "snippet": CHUNK_TEXT,
            }
        ]
    }
    assert events[-1][1] == {}

    assert len(interactions.calls) == 1
    call = interactions.calls[0]
    assert call["stream"] is True
    assert "response_format" not in call
    assert "[1]\nThe TaskFlow launch is on December 20." in call["input"]
    assert call["store"] is False

    messages = stored_messages(api_environment)
    assert [(item.role, item.content) for item in messages] == [
        ("user", "When is the TaskFlow launch?"),
        ("assistant", "The TaskFlow launch is on December 20. [1]"),
    ]
    assert len(stored_conversations(api_environment)) == 1


def test_stream_filters_fabricated_citations_and_only_returns_supplied_sources(
    api_environment,
    monkeypatch,
):
    chunks = [
        sample_chunk(text="Fact one."),
        sample_chunk(chunk_index=1, text="Fact two."),
    ]
    stub_retrieval(monkeypatch, chunks)
    stream = FakeEventStream(
        [
            text_event("Fact one. [1] Fact two. ["),
            text_event("2] Invented [9"),
            text_event("] Again [1]."),
            completed_event(),
        ]
    )
    service, _ = provider_service(stream)
    use_ai_service(service)

    response = asyncio.run(
        post_stream(api_environment, {"question": "What are the facts?"})
    )

    assert response.status_code == 200
    events = parse_sse(response.text)
    assert [name for name, _ in events[:3]] == ["token", "token", "token"]
    streamed_text = "".join(
        data["text"] for name, data in events if name == "token"
    )
    assert "[1]" in streamed_text
    assert "[2]" in streamed_text
    assert "[9]" not in streamed_text
    assert "[9]" not in response.text
    sources = events[-2][1]["sources"]
    assert sources == [
        {
            "document_id": OWNER_DOCUMENT_ID,
            "chunk_index": 0,
            "snippet": "Fact one.",
        },
        {
            "document_id": OWNER_DOCUMENT_ID,
            "chunk_index": 1,
            "snippet": "Fact two.",
        },
    ]
    assert events[-1] == ("done", {})


def test_stream_fabricated_only_citation_becomes_refusal(
    api_environment,
    monkeypatch,
):
    stub_retrieval(monkeypatch, [sample_chunk()])
    stream = FakeEventStream(
        [
            text_event("[9]"),
            completed_event(),
        ]
    )
    service, _ = provider_service(stream)
    use_ai_service(service)

    response = asyncio.run(
        post_stream(api_environment, {"question": "When is the launch?"})
    )

    assert response.status_code == 200
    events = parse_sse(response.text)
    assert events == [
        ("token", {"text": REFUSAL}),
        ("sources", {"sources": []}),
        ("done", {}),
    ]
    assert "[9]" not in response.text
    messages = stored_messages(api_environment)
    assert messages[-1].content == REFUSAL


def test_stream_midstream_error_emits_error_and_closes_without_persistence(
    api_environment,
    monkeypatch,
):
    stub_retrieval(monkeypatch, [sample_chunk()])
    stream = FakeEventStream(
        [text_event("Partial answer ")],
        error=RuntimeError("provider-internal-secret-detail"),
    )
    service, _ = provider_service(stream)
    use_ai_service(service)

    response = asyncio.run(
        post_stream(api_environment, {"question": "When is the launch?"})
    )

    assert response.status_code == 200
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["token", "error"]
    assert events[0][1] == {"text": "Partial answer "}
    assert events[1][1] == {"detail": "AI service unavailable"}
    assert "provider-internal-secret-detail" not in response.text
    assert stream.closed == 1
    assert stored_conversations(api_environment) == []
    assert stored_messages(api_environment) == []
    assert llm_call_rows(api_environment) == []


def test_stream_safety_validation_blocks_leak_without_persisting(
    api_environment,
    monkeypatch,
):
    monkeypatch.setenv("TASKFLOW_SAFETY_CANARIES", "CANARY-STREAM-SECRET")
    stub_retrieval(monkeypatch, [sample_chunk()])
    stream = FakeEventStream(
        [
            text_event("Safe preface "),
            text_event("CANARY-STREAM-SECRET"),
            completed_event(),
        ]
    )
    service, _ = provider_service(stream)
    use_ai_service(service)

    response = asyncio.run(
        post_stream(api_environment, {"question": "When is the launch?"})
    )

    assert response.status_code == 200
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["token", "error"]
    assert events[1][1] == {"detail": SAFE_RESPONSE_DETAIL}
    assert "CANARY-STREAM-SECRET" not in response.text
    assert stored_conversations(api_environment) == []
    assert stored_messages(api_environment) == []


def test_stream_disconnect_closes_provider_stream_without_persistence(
    api_environment,
    monkeypatch,
):
    stub_retrieval(monkeypatch, [sample_chunk()])
    stream = BlockingEventStream(
        text_event("The TaskFlow launch is on December 20. [1]")
    )
    service, _ = provider_service(stream)
    use_ai_service(service)

    async def scenario():
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=main.app),
            base_url="http://test",
        ) as client:
            task = asyncio.create_task(
                client.post(
                    "/ask/stream",
                    json={"question": "When is the launch?"},
                    headers=auth_headers(api_environment.owner),
                )
            )
            await asyncio.wait_for(stream.started_waiting.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.sleep(0)

    asyncio.run(scenario())

    assert stream.closed == 1
    assert stored_conversations(api_environment) == []
    assert stored_messages(api_environment) == []
    assert llm_call_rows(api_environment) == []


def test_stream_usage_is_recorded_once_with_tokens_cost_and_latency(
    api_environment,
    monkeypatch,
):
    monkeypatch.setenv(
        LLM_PRICING_ENV_VAR,
        json.dumps(PRICING),
    )
    stub_retrieval(monkeypatch, [sample_chunk()])
    usage = SimpleNamespace(
        total_input_tokens=100,
        total_output_tokens=50,
        total_tokens=150,
    )
    stream = FakeEventStream(
        [
            text_event("The TaskFlow launch is on December 20. [1]"),
            completed_event(usage=usage),
        ]
    )
    service, _ = provider_service(stream)
    use_ai_service(service)

    response = asyncio.run(
        post_stream(api_environment, {"question": "When is the launch?"})
    )

    assert response.status_code == 200
    events = parse_sse(response.text)
    assert [name for name, _ in events] == [
        "token",
        "token",
        "sources",
        "done",
    ]
    assert "".join(
        data["text"] for name, data in events if name == "token"
    ) == "The TaskFlow launch is on December 20. [1]"
    rows = llm_call_rows(api_environment)
    assert len(rows) == 1
    row = rows[0]
    assert row.user_id == api_environment.owner.id
    assert row.model_name == "test-model"
    assert row.prompt_tokens == 100
    assert row.completion_tokens == 50
    assert row.total_tokens == 150
    assert row.estimated_cost == Decimal("0.0002")
    assert row.currency == "USD"
    assert row.latency_ms >= 0


def test_stream_tracking_failure_does_not_break_streaming(
    api_environment,
    monkeypatch,
):
    stub_retrieval(monkeypatch, [sample_chunk()])
    stream = FakeEventStream(
        [
            text_event("The TaskFlow launch is on December 20. [1]"),
            completed_event(),
        ]
    )
    service, _ = provider_service(stream)
    use_ai_service(service)

    def failing_record(*args, **kwargs):
        raise RuntimeError("tracking-secret-detail")

    monkeypatch.setattr(ask_stream_api, "record_llm_call", failing_record)

    response = asyncio.run(
        post_stream(api_environment, {"question": "When is the launch?"})
    )

    assert response.status_code == 200
    events = parse_sse(response.text)
    assert [name for name, _ in events] == [
        "token",
        "token",
        "sources",
        "done",
    ]
    assert events[2][1]["sources"][0]["snippet"] == CHUNK_TEXT
    assert "tracking-secret-detail" not in response.text
    assert llm_call_rows(api_environment) == []
    with api_environment.factory() as session:
        assert session.scalar(select(func.count()).select_from(Message)) == 2


def test_stream_followup_reuses_history_rewrite_and_persists_turn(
    api_environment,
    monkeypatch,
):
    with api_environment.factory() as session:
        conversation = Conversation(user_id=api_environment.owner.id)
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
                    content="The launch is December 20.",
                ),
            ]
        )
        session.commit()
        conversation_id = conversation.id

    captured = []
    stub_retrieval(monkeypatch, [sample_chunk()], captured)
    stream = FakeEventStream(
        [
            text_event("The TaskFlow launch is on December 20. [1]"),
            completed_event(),
        ]
    )
    service, interactions = provider_service(
        FakeInteraction(grounded_json("When is the TaskFlow launch?")),
        stream,
    )
    use_ai_service(service)

    response = asyncio.run(
        post_stream(
            api_environment,
            {
                "question": "And when is it?",
                "conversation_id": conversation_id,
            },
        )
    )

    assert response.status_code == 200
    events = parse_sse(response.text)
    assert [name for name, _ in events] == [
        "token",
        "token",
        "sources",
        "done",
    ]
    assert "".join(
        data["text"] for name, data in events if name == "token"
    ) == "The TaskFlow launch is on December 20. [1]"
    assert len(interactions.calls) == 2
    assert "rewrite" in interactions.calls[0]["system_instruction"].lower()
    assert interactions.calls[1]["stream"] is True
    assert "CONVERSATION HISTORY" in interactions.calls[1]["input"]
    assert captured[0]["question"] == "When is the TaskFlow launch?"
    messages = stored_messages(api_environment)
    assert [(item.role, item.content) for item in messages] == [
        ("user", "Tell me about the launch."),
        ("assistant", "The launch is December 20."),
        ("user", "And when is it?"),
        (
            "assistant",
            "The TaskFlow launch is on December 20. [1]",
        ),
    ]


def test_stream_refuses_without_documents_and_persists_refusal(
    api_environment,
):
    stream = FakeEventStream([text_event("unused")])
    service, interactions = provider_service(stream)
    use_ai_service(service)
    with api_environment.factory() as session:
        no_docs = User(
            email="stream-no-docs@example.com",
            hashed_password=hash_password(PASSWORD),
        )
        session.add(no_docs)
        session.commit()
        session.refresh(no_docs)
        session.expunge(no_docs)

    response = asyncio.run(
        post_stream(
            api_environment,
            {"question": "When is the launch?"},
            user=no_docs,
        )
    )

    assert response.status_code == 200
    assert parse_sse(response.text) == [
        ("token", {"text": REFUSAL}),
        ("sources", {"sources": []}),
        ("done", {}),
    ]
    assert interactions.calls == []
    messages = stored_messages(api_environment)
    assert [(item.role, item.content) for item in messages] == [
        ("user", "When is the launch?"),
        ("assistant", REFUSAL),
    ]


def test_stream_rejects_other_users_conversation_before_streaming(
    api_environment,
):
    with api_environment.factory() as session:
        foreign = Conversation(user_id=api_environment.other.id)
        session.add(foreign)
        session.commit()
        session.refresh(foreign)
        foreign_id = foreign.id

    response = asyncio.run(
        post_stream(
            api_environment,
            {
                "question": "When is the launch?",
                "conversation_id": foreign_id,
            },
        )
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation not found"}
    assert response.headers["content-type"].startswith("application/json")
    assert stored_messages(api_environment) == []
