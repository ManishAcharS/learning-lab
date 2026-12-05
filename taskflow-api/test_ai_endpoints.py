"""Endpoint tests for POST /ai/ask using an injected fake provider service.

No test requires a real Gemini key or makes a network call to the provider.
"""

import json
from contextlib import contextmanager

import httpx2
import pytest
from fastapi.testclient import TestClient
from google.genai import _interactions_errors as interaction_errors
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import main
from ai_service import (
    AIAnswer,
    AIService,
    AIProviderAuthenticationFailed,
    AIProviderRateLimited,
    AIProviderResponseError,
    AIProviderTimeout,
    AIProviderUnavailable,
    AIStructuredOutputError,
    get_ai_service,
)
from database import Base, get_db
from deps import JWT_SECRET_ENV_VAR
from models import User
from observability import REQUEST_ID_HEADER
from security import create_access_token, hash_password

TEST_SECRET = (
    "test-only-ai-endpoint-secret-never-use-in-production-"
    "with-enough-length-for-hs256-tests"
)
TEST_EMAIL = "ai-user@example.com"
TEST_PASSWORD = "SuperSecretPassword123!"


class FakeAIService:
    """Deterministic stand-in for the real AI service."""

    def __init__(
        self,
        *,
        answer="Plan the release.",
        source_refs=None,
        uncertainty="",
        error=None,
    ):
        self.answer = answer
        self.source_refs = [] if source_refs is None else source_refs
        self.uncertainty = uncertainty
        self.error = error
        self.calls = []

    async def ask(self, prompt):
        self.calls.append(prompt)
        if self.error is not None:
            raise self.error
        return AIAnswer(
            answer=self.answer,
            source_refs=self.source_refs,
            uncertainty=self.uncertainty,
        )


PROVIDER_REQUEST = httpx2.Request(
    "POST",
    "https://generativelanguage.googleapis.com/v1beta/interactions",
)


class FakeInteraction:
    """Minimal stand-in for a Gemini Interaction object."""

    def __init__(self, output_text):
        self.output_text = output_text


class FakeInteractions:
    """Async provider seam that returns text or raises a configured error."""

    def __init__(self, *, output_text=None, error=None):
        self.output_text = output_text
        self.error = error

    async def create(self, **kwargs):
        if self.error is not None:
            raise self.error
        return FakeInteraction(self.output_text)


class FakeAio:
    def __init__(self, interactions):
        self.interactions = interactions


class FakeProviderClient:
    def __init__(self, interactions):
        self.aio = FakeAio(interactions)


def provider_service(*, output_text=None, error=None):
    """Build the real service around an offline fake provider client."""
    return AIService(
        api_key="test-only-key",
        model="test-model",
        client=FakeProviderClient(
            FakeInteractions(output_text=output_text, error=error)
        ),
    )


def provider_http_error(error_type, status_code):
    return error_type(
        "provider internal detail",
        response=httpx2.Response(status_code, request=PROVIDER_REQUEST),
        body=None,
    )


@contextmanager
def override_ai_service(service):
    """Inject a fake or keyless service for one request."""
    main.app.dependency_overrides[get_ai_service] = lambda: service
    try:
        yield service
    finally:
        main.app.dependency_overrides.pop(get_ai_service, None)


@pytest.fixture(autouse=True)
def configure_environment(monkeypatch):
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, TEST_SECRET)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    get_ai_service.cache_clear()
    yield
    get_ai_service.cache_clear()
    main.app.dependency_overrides.pop(get_ai_service, None)


@pytest.fixture
def session_factory(tmp_path):
    database = tmp_path / "test_ai_endpoints.db"
    engine = create_engine(
        f"sqlite:///{database.as_posix()}",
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
def user(session_factory):
    with session_factory() as session:
        account = User(
            email=TEST_EMAIL,
            hashed_password=hash_password(TEST_PASSWORD),
        )
        session.add(account)
        session.commit()
        session.refresh(account)
        session.expunge(account)
        return account


def auth_headers(user) -> dict[str, str]:
    token = create_access_token(str(user.id), TEST_SECRET)
    return {"Authorization": f"Bearer {token}"}


def ask(client, headers, payload):
    return client.post("/ai/ask", json=payload, headers=headers)


def test_ask_returns_the_structured_answer(client, user):
    fake = FakeAIService(
        answer="1. Freeze scope. 2. Verify. 3. Ship.",
        source_refs=["Release runbook"],
        uncertainty="Assumes the release window is unchanged.",
    )
    with override_ai_service(fake):
        response = ask(
            client,
            auth_headers(user),
            {"prompt": "  How should I plan the release?  "},
        )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "1. Freeze scope. 2. Verify. 3. Ship.",
        "source_refs": ["Release runbook"],
        "uncertainty": "Assumes the release window is unchanged.",
    }
    # The route trims user input before handing it to the service.
    assert fake.calls == ["How should I plan the release?"]
    assert response.headers[REQUEST_ID_HEADER]


def test_mocked_provider_response_returns_the_validated_answer(client, user):
    service = provider_service(
        output_text=json.dumps(
            {
                "answer": "## Plan\n\n1. Freeze scope.\n2. Ship.",
                "source_refs": ["Release runbook"],
                "uncertainty": "Assumes the release window is unchanged.",
            }
        )
    )

    with override_ai_service(service):
        response = ask(
            client,
            auth_headers(user),
            {"prompt": "How should I plan the release?"},
        )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "## Plan\n\n1. Freeze scope.\n2. Ship.",
        "source_refs": ["Release runbook"],
        "uncertainty": "Assumes the release window is unchanged.",
    }


@pytest.mark.parametrize(
    ("output_text", "error_factory", "expected_status", "expected_detail"),
    [
        (
            "this is not JSON",
            None,
            502,
            "AI service returned an invalid response",
        ),
        ("   ", None, 502, "AI service returned an invalid response"),
        (
            None,
            lambda: provider_http_error(interaction_errors.RateLimitError, 429),
            429,
            "AI service rate limit exceeded",
        ),
        (
            None,
            lambda: provider_http_error(
                interaction_errors.InternalServerError, 500
            ),
            502,
            "AI service unavailable",
        ),
        (
            None,
            lambda: interaction_errors.APITimeoutError(
                request=PROVIDER_REQUEST
            ),
            504,
            "AI service timed out",
        ),
    ],
    ids=[
        "malformed-json",
        "empty-output",
        "provider-429",
        "provider-500",
        "provider-timeout",
    ],
)
def test_mocked_provider_failures_return_safe_http_errors(
    client,
    user,
    output_text,
    error_factory,
    expected_status,
    expected_detail,
):
    error = error_factory() if error_factory else None
    service = provider_service(output_text=output_text, error=error)

    with override_ai_service(service):
        response = ask(
            client,
            auth_headers(user),
            {"prompt": "How should I plan the release?"},
        )

    # Provider failures and malformed output never escape as an unhandled 500.
    assert response.status_code == expected_status
    assert response.json() == {"detail": expected_detail}
    assert "provider internal detail" not in response.text


def test_ask_requires_authentication_without_calling_the_provider(client):
    fake = FakeAIService()
    with override_ai_service(fake):
        response = client.post("/ai/ask", json={"prompt": "hello"})

    assert response.status_code == 401
    assert response.json() == {"detail": "Could not validate credentials"}
    assert fake.calls == []


def test_ask_without_gemini_key_returns_503_without_provider_call(client, user):
    service = AIService(api_key="", model="unused-model")

    with override_ai_service(service):
        response = ask(
            client,
            auth_headers(user),
            {"prompt": "How should I plan the release?"},
        )

    assert response.status_code == 503
    assert response.json() == {"detail": "AI service is not configured"}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"prompt": ""},
        {"prompt": "   "},
        {"prompt": "x" * 2001},
        {"prompt": None},
        {"prompt": ["not", "a", "string"]},
    ],
    ids=[
        "missing",
        "empty",
        "whitespace",
        "too-long",
        "null",
        "wrong-type",
    ],
)
def test_invalid_prompt_returns_the_standard_422(client, user, payload):
    fake = FakeAIService()
    with override_ai_service(fake):
        response = ask(client, auth_headers(user), payload)

    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "validation_error"
    assert body["fields"]
    assert fake.calls == []


@pytest.mark.parametrize(
    ("error_type", "expected_status", "expected_detail"),
    [
        (AIProviderTimeout, 504, "AI service timed out"),
        (AIProviderRateLimited, 429, "AI service rate limit exceeded"),
        (AIProviderUnavailable, 502, "AI service unavailable"),
        (AIProviderAuthenticationFailed, 502, "AI service unavailable"),
        (
            AIProviderResponseError,
            502,
            "AI service returned an invalid response",
        ),
        (
            AIStructuredOutputError,
            502,
            "AI service returned an invalid response",
        ),
    ],
)
def test_provider_errors_return_controlled_http_errors(
    client,
    user,
    error_type,
    expected_status,
    expected_detail,
):
    fake = FakeAIService(error=error_type())
    with override_ai_service(fake):
        response = ask(
            client,
            auth_headers(user),
            {"prompt": "How should I plan the release?"},
        )

    assert response.status_code == expected_status
    assert response.json() == {"detail": expected_detail}


def test_provider_internals_are_not_leaked_to_the_client(client, user):
    fake = FakeAIService(
        error=AIProviderUnavailable(
            "provider said: secret-provider-key and internal request id"
        )
    )
    with override_ai_service(fake):
        response = ask(
            client,
            auth_headers(user),
            {"prompt": "How should I plan the release?"},
        )

    assert response.status_code == 502
    assert response.json() == {"detail": "AI service unavailable"}
    assert "secret-provider-key" not in response.text
    assert "internal request id" not in response.text
