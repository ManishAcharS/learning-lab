"""Unit tests for the AI service wrapper and safe provider-error mapping.

Every test uses a fake provider client. No network request is made and no real
API key is required.
"""

import asyncio
import logging

import httpx2
import openai
import pytest

import ai_service
from ai_service import (
    AI_INSTRUCTIONS,
    AI_MAX_OUTPUT_TOKENS,
    DEFAULT_OPENAI_MODEL,
    AIService,
    AIServiceNotConfigured,
    AIProviderAuthenticationFailed,
    AIProviderRateLimited,
    AIProviderResponseError,
    AIProviderTimeout,
    AIProviderUnavailable,
    get_ai_service,
)
from observability import APP_LOGGER_NAME

REQUEST = httpx2.Request(
    "POST",
    "https://api.openai.com/v1/responses",
)


class FakeResponse:
    """Minimal stand-in for an OpenAI Responses API object."""

    def __init__(self, output_text):
        self.output_text = output_text


class FakeResponses:
    """Record calls and return a configured response or raise an error."""

    def __init__(self, *, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeClient:
    """Minimal AsyncOpenAI replacement exposing only ``responses``."""

    def __init__(self, responses):
        self.responses = responses


def http_response(status_code: int) -> httpx2.Response:
    return httpx2.Response(status_code, request=REQUEST)


def rate_limit_error() -> openai.RateLimitError:
    return openai.RateLimitError(
        "provider rate limited",
        response=http_response(429),
        body=None,
    )


def authentication_error() -> openai.AuthenticationError:
    return openai.AuthenticationError(
        "provider rejected the key",
        response=http_response(401),
        body=None,
    )


def status_error() -> openai.APIStatusError:
    return openai.APIStatusError(
        "provider internal detail",
        response=http_response(500),
        body=None,
    )


@pytest.fixture(autouse=True)
def reset_service_cache():
    """Keep the process-wide singleton and cached env values per-test."""
    get_ai_service.cache_clear()
    yield
    get_ai_service.cache_clear()


@pytest.fixture(autouse=True)
def capture_application_logs(caplog):
    caplog.set_level(logging.INFO, logger=APP_LOGGER_NAME)
    return caplog


def test_get_ai_service_reads_key_and_model_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-only")
    monkeypatch.setenv("OPENAI_MODEL", "custom-test-model")

    service = get_ai_service()

    assert isinstance(service, AIService)
    assert service.model == "custom-test-model"
    # The process-wide service is reused rather than rebuilt per request.
    assert get_ai_service() is service


def test_get_ai_service_uses_the_default_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-only")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    assert get_ai_service().model == DEFAULT_OPENAI_MODEL


def test_missing_key_does_not_construct_a_client_or_call_provider():
    class ExplodingClient:
        @property
        def responses(self):
            raise AssertionError("provider must not be reached without a key")

    service = AIService(
        api_key="",
        model="test-model",
        client=ExplodingClient(),
    )

    with pytest.raises(AIServiceNotConfigured):
        asyncio.run(service.ask("hello"))


def test_ask_sends_instructions_separately_from_user_input():
    fake_responses = FakeResponses(response=FakeResponse("Plan the release."))
    client = FakeClient(fake_responses)
    service = AIService(api_key="sk-test-only", model="test-model", client=client)

    answer = asyncio.run(service.ask("User asks for a release plan"))

    assert answer == "Plan the release."
    call = fake_responses.calls[0]
    assert call["instructions"] == AI_INSTRUCTIONS
    assert call["input"] == "User asks for a release plan"
    assert call["model"] == "test-model"
    assert call["max_output_tokens"] == AI_MAX_OUTPUT_TOKENS
    assert "User asks" not in call["instructions"]
    assert "project assistant" in call["instructions"]


def test_client_is_created_once_and_reused_across_calls(monkeypatch):
    created = []

    class RecordingAsyncOpenAI:
        def __init__(self, **kwargs):
            created.append(kwargs)
            self.responses = FakeResponses(
                response=FakeResponse("advice")
            )

    monkeypatch.setattr(ai_service, "AsyncOpenAI", RecordingAsyncOpenAI)
    service = AIService(api_key="sk-test-only", model="test-model")

    asyncio.run(service.ask("first"))
    asyncio.run(service.ask("second"))

    assert len(created) == 1
    assert created[0]["api_key"] == "sk-test-only"
    assert created[0]["max_retries"] == 0


@pytest.mark.parametrize(
    ("error_factory", "expected_error"),
    [
        (lambda: openai.APITimeoutError(request=REQUEST), AIProviderTimeout),
        (lambda: openai.APIConnectionError(request=REQUEST), AIProviderUnavailable),
        (rate_limit_error, AIProviderRateLimited),
        (authentication_error, AIProviderAuthenticationFailed),
        (status_error, AIProviderUnavailable),
        (lambda: openai.OpenAIError("generic provider failure"), AIProviderUnavailable),
    ],
)
def test_provider_errors_map_to_safe_domain_errors(
    error_factory,
    expected_error,
):
    service = AIService(
        api_key="sk-test-only",
        model="test-model",
        client=FakeClient(FakeResponses(error=error_factory())),
    )

    with pytest.raises(expected_error) as exc_info:
        asyncio.run(service.ask("question"))

    assert 400 <= exc_info.value.status_code < 600
    assert exc_info.value.public_detail


def test_empty_provider_output_is_rejected():
    service = AIService(
        api_key="sk-test-only",
        model="test-model",
        client=FakeClient(FakeResponses(response=FakeResponse("   "))),
    )

    with pytest.raises(AIProviderResponseError):
        asyncio.run(service.ask("question"))


def test_logs_never_contain_prompt_answer_or_api_key(caplog):
    prompt = "PROMPT-SECRET-123"
    answer = "ANSWER-SECRET-456"
    api_key = "sk-super-secret-key"
    service = AIService(
        api_key=api_key,
        model="test-model",
        client=FakeClient(FakeResponses(response=FakeResponse(answer))),
    )

    asyncio.run(service.ask(prompt))

    assert "ai.request completed" in caplog.text
    assert "model=test-model" in caplog.text
    for secret in (prompt, answer, api_key):
        assert secret not in caplog.text


def test_failure_log_omits_provider_message_and_user_content(caplog):
    prompt = "PROMPT-SECRET-789"
    service = AIService(
        api_key="sk-test-only",
        model="test-model",
        client=FakeClient(FakeResponses(error=status_error())),
    )

    with pytest.raises(AIProviderUnavailable):
        asyncio.run(service.ask(prompt))

    assert "ai.request failed" in caplog.text
    assert "outcome=provider_status" in caplog.text
    assert "provider internal detail" not in caplog.text
    assert prompt not in caplog.text
