"""Offline tests for LLM usage tracking, cost calculation, and admin usage.

No test contacts Gemini or requires a real API key. Provider calls use a fake
client behind the real ``AIService``, retrieval is stubbed, and the database is
an isolated temporary SQLite database.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

import app.api.ask as ask_api
import main
from ai_service import AIService, get_ai_service
from app.ai.retrieval import RetrievedChunk
from app.ai.usage import (
    DEFAULT_CURRENCY,
    LLM_PRICING_ENV_VAR,
    LLMCallMetrics,
    estimate_cost,
    extract_token_usage,
    load_pricing_config,
)
from app.models.llm_call import LlmCall
from database import Base, get_db
from deps import JWT_SECRET_ENV_VAR
from embedding_service import get_embedding_service
from models import Conversation, Document, Message, User
from security import create_access_token, hash_password

TEST_SECRET = (
    "test-only-usage-secret-never-use-in-production-"
    "with-enough-length-for-hs256-tests"
)
ADMIN_EMAIL = "usage-admin@example.com"
USER_EMAIL = "usage-user@example.com"
PASSWORD = "SuperSecretPassword123!"
USER_DOCUMENT_ID = "usage-owned-document"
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
    def __init__(self, output_text, usage=None):
        self.output_text = output_text
        if usage is not None:
            self.usage = usage


class FakeInteractions:
    def __init__(self, outputs, usage=None):
        self.outputs = list(outputs)
        self.usage = usage
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        index = min(len(self.calls) - 1, len(self.outputs) - 1)
        return FakeInteraction(self.outputs[index], self.usage)


class FakeAio:
    def __init__(self, interactions):
        self.interactions = interactions


class FakeProviderClient:
    def __init__(self, interactions):
        self.aio = FakeAio(interactions)


def provider_service(outputs, *, usage=None):
    interactions = FakeInteractions(outputs, usage=usage)
    service = AIService(
        api_key="test-only-key",
        model="test-model",
        client=FakeProviderClient(interactions),
    )
    return service, interactions


def grounded_json(answer, *, source_refs=None, uncertainty=""):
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


def stub_retrieval(monkeypatch, chunks):
    async def fake_retrieve(
        question,
        document_ids,
        *,
        k,
        user_id,
        db,
        embedding_service,
    ):
        return list(chunks)

    monkeypatch.setattr(ask_api, "retrieve", fake_retrieve)


def sample_chunk():
    return RetrievedChunk(
        document_id=USER_DOCUMENT_ID,
        chunk_index=0,
        text=CHUNK_TEXT,
        similarity=0.93,
    )


def set_pricing(monkeypatch, pricing=None):
    monkeypatch.setenv(
        LLM_PRICING_ENV_VAR,
        json.dumps(PRICING if pricing is None else pricing),
    )


@pytest.fixture
def api_environment(tmp_path, monkeypatch):
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, TEST_SECRET)
    monkeypatch.delenv(LLM_PRICING_ENV_VAR, raising=False)
    get_ai_service.cache_clear()
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'usage-api.db').as_posix()}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )
    with factory() as session:
        admin = User(
            email=ADMIN_EMAIL,
            hashed_password=hash_password(PASSWORD),
            is_admin=True,
        )
        user = User(
            email=USER_EMAIL,
            hashed_password=hash_password(PASSWORD),
            is_admin=False,
        )
        session.add_all([admin, user])
        session.commit()
        session.refresh(admin)
        session.refresh(user)
        session.add(
            Document(
                id=USER_DOCUMENT_ID,
                user_id=user.id,
                filename="usage.txt",
                content_hash="c" * 64,
                text=CHUNK_TEXT,
            )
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
    client = TestClient(main.app)
    environment = SimpleNamespace(
        client=client,
        admin=admin,
        user=user,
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


def llm_call_rows(environment):
    with environment.factory() as session:
        return list(session.scalars(select(LlmCall).order_by(LlmCall.id)))


# ---------------------------------------------------------------------------
# Pricing and metadata helpers
# ---------------------------------------------------------------------------


def test_cost_calculation_uses_prompt_and_completion_rates(monkeypatch):
    set_pricing(monkeypatch)

    cost = estimate_cost(
        100,
        50,
        input_price_per_million="1.0",
        output_price_per_million="2.0",
    )

    assert cost == Decimal("0.0002")
    assert load_pricing_config()["test-model"].currency == "USD"
    assert (
        estimate_cost(
            100,
            50,
            input_price_per_million="3.0",
            output_price_per_million="0.0",
        )
        == Decimal("0.0003")
    )


def test_cost_is_unavailable_without_tokens_or_valid_rates():
    assert (
        estimate_cost(
            None,
            50,
            input_price_per_million="1.0",
            output_price_per_million="2.0",
        )
        is None
    )
    assert (
        estimate_cost(
            100,
            None,
            input_price_per_million="1.0",
            output_price_per_million="2.0",
        )
        is None
    )
    assert (
        estimate_cost(
            100,
            50,
            input_price_per_million="-1",
            output_price_per_million="2.0",
        )
        is None
    )


def test_invalid_pricing_config_is_ignored_safely(monkeypatch):
    monkeypatch.setenv(LLM_PRICING_ENV_VAR, "{not valid json")
    assert load_pricing_config() == {}

    monkeypatch.setenv(
        LLM_PRICING_ENV_VAR,
        json.dumps({"test-model": {"input_price_per_million": "bad"}}),
    )
    assert load_pricing_config() == {}


def test_missing_usage_metadata_is_not_invented():
    interaction = SimpleNamespace(output_text="unused")

    assert extract_token_usage(interaction) == (None, None, None)


def test_usage_extraction_supports_current_interaction_shape():
    interaction = SimpleNamespace(
        usage=SimpleNamespace(
            total_input_tokens=120,
            total_output_tokens=30,
            total_tokens=150,
        )
    )

    assert extract_token_usage(interaction) == (120, 30, 150)


# ---------------------------------------------------------------------------
# /ask integration
# ---------------------------------------------------------------------------


def test_ask_records_one_usage_row_with_tokens_cost_and_model(
    api_environment,
    monkeypatch,
):
    set_pricing(monkeypatch)
    stub_retrieval(monkeypatch, [sample_chunk()])
    usage = SimpleNamespace(
        total_input_tokens=100,
        total_output_tokens=50,
        total_tokens=150,
    )
    service, interactions = provider_service(
        [
            grounded_json(
                "The TaskFlow launch is on December 20. [1]",
                source_refs=[f"[1] {USER_DOCUMENT_ID}#0"],
            )
        ],
        usage=usage,
    )
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": "When is the launch?"},
        headers=auth_headers(api_environment.user),
    )

    assert response.status_code == 200
    assert len(interactions.calls) == 1
    rows = llm_call_rows(api_environment)
    assert len(rows) == 1
    row = rows[0]
    assert row.user_id == api_environment.user.id
    assert row.model_name == "test-model"
    assert row.prompt_tokens == 100
    assert row.completion_tokens == 50
    assert row.total_tokens == 150
    assert row.estimated_cost == Decimal("0.0002")
    assert row.currency == "USD"
    assert row.latency_ms >= 0


def test_ask_records_separate_rows_for_rewrite_and_answer_calls(
    api_environment,
    monkeypatch,
):
    set_pricing(monkeypatch)
    with api_environment.factory() as session:
        conversation = Conversation(user_id=api_environment.user.id)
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

    stub_retrieval(monkeypatch, [sample_chunk()])
    usage = SimpleNamespace(
        total_input_tokens=10,
        total_output_tokens=5,
    )
    service, interactions = provider_service(
        [
            grounded_json("When is the TaskFlow launch?"),
            grounded_json(
                "The TaskFlow launch is on December 20. [1]",
                source_refs=[f"[1] {USER_DOCUMENT_ID}#0"],
            ),
        ],
        usage=usage,
    )
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={
            "question": "And when is it?",
            "conversation_id": conversation_id,
        },
        headers=auth_headers(api_environment.user),
    )

    assert response.status_code == 200
    assert len(interactions.calls) == 2
    rows = llm_call_rows(api_environment)
    assert len(rows) == 2
    for row in rows:
        assert row.user_id == api_environment.user.id
        assert row.model_name == "test-model"
        assert row.prompt_tokens == 10
        assert row.completion_tokens == 5
        assert row.total_tokens == 15
        assert row.estimated_cost == Decimal("0.00002")
        assert row.currency == "USD"


def test_ask_missing_usage_metadata_stores_nulls(api_environment, monkeypatch):
    set_pricing(monkeypatch)
    stub_retrieval(monkeypatch, [sample_chunk()])
    service, interactions = provider_service(
        [
            grounded_json(
                "The TaskFlow launch is on December 20. [1]",
                source_refs=[f"[1] {USER_DOCUMENT_ID}#0"],
            )
        ]
    )
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": "When is the launch?"},
        headers=auth_headers(api_environment.user),
    )

    assert response.status_code == 200
    assert len(interactions.calls) == 1
    rows = llm_call_rows(api_environment)
    assert len(rows) == 1
    row = rows[0]
    assert row.prompt_tokens is None
    assert row.completion_tokens is None
    assert row.total_tokens is None
    assert row.estimated_cost is None
    assert row.model_name == "test-model"
    assert row.latency_ms >= 0


def test_ask_without_pricing_records_tokens_but_no_cost(
    api_environment,
    monkeypatch,
):
    stub_retrieval(monkeypatch, [sample_chunk()])
    usage = SimpleNamespace(
        total_input_tokens=100,
        total_output_tokens=50,
        total_tokens=150,
    )
    service, _ = provider_service(
        [
            grounded_json(
                "The TaskFlow launch is on December 20. [1]",
                source_refs=[f"[1] {USER_DOCUMENT_ID}#0"],
            )
        ],
        usage=usage,
    )
    use_ai_service(service)

    response = api_environment.client.post(
        "/ask",
        json={"question": "When is the launch?"},
        headers=auth_headers(api_environment.user),
    )

    assert response.status_code == 200
    row = llm_call_rows(api_environment)[0]
    assert row.prompt_tokens == 100
    assert row.completion_tokens == 50
    assert row.total_tokens == 150
    assert row.estimated_cost is None
    assert row.currency is None


def test_tracking_failure_does_not_break_successful_ask(
    api_environment,
    monkeypatch,
):
    stub_retrieval(monkeypatch, [sample_chunk()])
    service, _ = provider_service(
        [
            grounded_json(
                "The TaskFlow launch is on December 20. [1]",
                source_refs=[f"[1] {USER_DOCUMENT_ID}#0"],
            )
        ]
    )
    use_ai_service(service)

    def failing_record(*args, **kwargs):
        raise RuntimeError("tracking-secret-detail")

    monkeypatch.setattr(ask_api, "record_llm_call", failing_record)

    response = api_environment.client.post(
        "/ask",
        json={"question": "When is the launch?"},
        headers=auth_headers(api_environment.user),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The TaskFlow launch is on December 20. [1]"
    assert "tracking-secret-detail" not in response.text
    assert llm_call_rows(api_environment) == []
    with api_environment.factory() as session:
        assert session.scalar(select(func.count()).select_from(Message)) == 2


# ---------------------------------------------------------------------------
# Admin endpoint
# ---------------------------------------------------------------------------


def seed_usage_rows(environment):
    today = datetime.now(timezone.utc)
    yesterday = today - timedelta(days=1)
    with environment.factory() as session:
        session.add_all(
            [
                LlmCall(
                    user_id=environment.user.id,
                    model_name="test-model",
                    prompt_tokens=100,
                    completion_tokens=50,
                    total_tokens=150,
                    latency_ms=40,
                    estimated_cost=Decimal("0.0002"),
                    currency="USD",
                    created_at=today,
                ),
                LlmCall(
                    user_id=environment.user.id,
                    model_name="test-model",
                    prompt_tokens=50,
                    completion_tokens=25,
                    total_tokens=75,
                    latency_ms=30,
                    estimated_cost=Decimal("0.0001"),
                    currency="USD",
                    created_at=today,
                ),
                LlmCall(
                    user_id=environment.user.id,
                    model_name="test-model",
                    prompt_tokens=None,
                    completion_tokens=None,
                    total_tokens=None,
                    latency_ms=20,
                    estimated_cost=None,
                    currency=None,
                    created_at=yesterday,
                ),
            ]
        )
        session.commit()
    return today.date().isoformat(), yesterday.date().isoformat()


def test_admin_usage_returns_daily_aggregates(api_environment):
    today, yesterday = seed_usage_rows(api_environment)

    response = api_environment.client.get(
        "/admin/usage?days=7",
        headers=auth_headers(api_environment.admin),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["days"] == 7
    assert body["daily"] == [
        {
            "date": yesterday,
            "call_count": 1,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "estimated_cost": None,
            "currency": None,
        },
        {
            "date": today,
            "call_count": 2,
            "prompt_tokens": 150,
            "completion_tokens": 75,
            "total_tokens": 225,
            "estimated_cost": pytest.approx(0.0003),
            "currency": "USD",
        },
    ]


def test_admin_usage_respects_days_window(api_environment):
    today, _ = seed_usage_rows(api_environment)
    old = datetime.now(timezone.utc) - timedelta(days=10)
    with api_environment.factory() as session:
        session.add(
            LlmCall(
                user_id=api_environment.user.id,
                model_name="test-model",
                prompt_tokens=999,
                completion_tokens=999,
                total_tokens=1998,
                latency_ms=10,
                estimated_cost=Decimal("1.0"),
                currency="USD",
                created_at=old,
            )
        )
        session.commit()

    response = api_environment.client.get(
        "/admin/usage?days=1",
        headers=auth_headers(api_environment.admin),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["days"] == 1
    assert [day["date"] for day in body["daily"]] == [today]


@pytest.mark.parametrize("days", [0, -1, 91, "abc"])
def test_admin_usage_validates_days_parameter(api_environment, days):
    response = api_environment.client.get(
        f"/admin/usage?days={days}",
        headers=auth_headers(api_environment.admin),
    )

    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "validation_error"
    assert body["fields"][0]["field"] == "days"


def test_admin_usage_requires_admin_role(api_environment):
    response = api_environment.client.get(
        "/admin/usage?days=7",
        headers=auth_headers(api_environment.user),
    )

    assert response.status_code == 403
    assert response.json() == {"detail": "Administrator access required"}


def test_admin_usage_requires_authentication(api_environment):
    response = api_environment.client.get("/admin/usage?days=7")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {"detail": "Could not validate credentials"}


def test_admin_usage_defaults_to_seven_days(api_environment):
    response = api_environment.client.get(
        "/admin/usage",
        headers=auth_headers(api_environment.admin),
    )

    assert response.status_code == 200
    assert response.json() == {"days": 7, "daily": []}
    assert DEFAULT_CURRENCY == "USD"
    assert LLMCallMetrics(
        model_name="test-model",
        latency_ms=1,
    ).prompt_tokens is None
