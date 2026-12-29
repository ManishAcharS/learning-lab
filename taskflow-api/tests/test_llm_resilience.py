"""Offline tests for LLM timeout, retry, fallback, and circuit breaker behavior.

Every provider is faked. No test contacts Gemini, requires a real API key, or
waits on production backoff delays.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx2
import pytest
from google.genai import _interactions_errors as interaction_errors

from ai_service import (
    AIService,
    AIProviderCircuitOpen,
    AIProviderRateLimited,
    AIProviderResponseError,
    AIProviderTimeout,
    AIProviderUnavailable,
    get_ai_service,
)
from app.ai import llm_client
from app.ai.llm_client import (
    DEFAULT_BACKOFF_BASE_SECONDS,
    DEFAULT_BACKOFF_MAX_SECONDS,
    DEFAULT_CIRCUIT_FAILURE_THRESHOLD,
    DEFAULT_CIRCUIT_RESET_SECONDS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT_SECONDS,
    CircuitBreaker,
    load_resilience_config,
)
from observability import APP_LOGGER_NAME

REQUEST = httpx2.Request(
    "POST",
    "https://generativelanguage.googleapis.com/v1beta/interactions",
)


class FakeInteraction:
    def __init__(self, output_text, *, usage=None):
        self.output_text = output_text
        if usage is not None:
            self.usage = usage


class FakeAio:
    def __init__(self, interactions):
        self.interactions = interactions


class FakeClient:
    def __init__(self, interactions):
        self.aio = FakeAio(interactions)


class FakeInteractions:
    """Provider stand-in driven by a handler ``(kwargs, call_number)``."""

    def __init__(self, handler):
        self.handler = handler
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        result = self.handler(kwargs, len(self.calls))
        if inspect.isawaitable(result):
            result = await result
        if isinstance(result, BaseException):
            raise result
        return result


class FakeEventStream:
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


def structured_text(answer: str = "Plan it.") -> str:
    return json.dumps(
        {"answer": answer, "source_refs": [], "uncertainty": ""}
    )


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


def provider_response(status_code: int) -> httpx2.Response:
    return httpx2.Response(status_code, request=REQUEST)


def server_error(message: str = "provider-internal-secret-detail"):
    return interaction_errors.InternalServerError(
        message,
        response=provider_response(500),
        body=None,
    )


def rate_limit_error(message: str = "provider rate limit secret"):
    return interaction_errors.RateLimitError(
        message,
        response=provider_response(429),
        body=None,
    )


def bad_request_error(message: str = "provider validation secret"):
    return interaction_errors.BadRequestError(
        message,
        response=provider_response(400),
        body=None,
    )


def validation_error():
    return interaction_errors.APIResponseValidationError(
        provider_response(200),
        {"unexpected": "provider validation secret"},
    )


def make_service(interactions, **kwargs) -> AIService:
    return AIService(
        api_key="test-only-key",
        model=kwargs.pop("model", "primary-model"),
        client=FakeClient(interactions),
        **kwargs,
    )


@pytest.fixture(autouse=True)
def clear_service_cache():
    get_ai_service.cache_clear()
    yield
    get_ai_service.cache_clear()


@pytest.fixture(autouse=True)
def capture_logs(caplog):
    caplog.set_level(logging.INFO, logger=APP_LOGGER_NAME)
    return caplog


def test_each_attempt_has_a_timeout_and_retries_are_bounded():
    async def slow_handler(kwargs, call_number):
        await asyncio.sleep(5)
        return FakeInteraction(structured_text())

    interactions = FakeInteractions(slow_handler)
    delays = []
    service = make_service(
        interactions,
        timeout=0.01,
        max_retries=2,
        backoff_base_seconds=0.0,
        backoff_max_seconds=0.0,
        sleep=delays.append,
    )

    with pytest.raises(AIProviderTimeout) as exc_info:
        asyncio.run(service.ask("question"))

    assert len(interactions.calls) == 3
    assert len(delays) == 2
    assert exc_info.value.status_code == 504
    assert exc_info.value.public_detail == "AI service timed out"


def test_transient_failure_retries_with_exponential_backoff_and_jitter(
    monkeypatch,
):
    interactions = FakeInteractions(
        lambda kwargs, call_number: (
            server_error()
            if call_number < 3
            else FakeInteraction(structured_text("Recovered."))
        )
    )
    delays = []
    jitter_factors = iter([0.5, 1.0])
    monkeypatch.setattr(
        llm_client.random,
        "uniform",
        lambda low, high: next(jitter_factors),
    )
    service = make_service(
        interactions,
        max_retries=2,
        backoff_base_seconds=0.5,
        backoff_max_seconds=8.0,
        sleep=delays.append,
    )

    answer = asyncio.run(service.ask("question"))

    assert answer.answer == "Recovered."
    assert len(interactions.calls) == 3
    assert delays == [0.25, 1.0]


def test_server_error_is_retried_three_times_then_fails_safely(caplog):
    secret = "provider-internal-secret-detail"
    interactions = FakeInteractions(lambda kwargs, n: server_error(secret))
    delays = []
    service = make_service(
        interactions,
        max_retries=2,
        backoff_base_seconds=0.0,
        backoff_max_seconds=0.0,
        sleep=delays.append,
    )

    with pytest.raises(AIProviderUnavailable) as exc_info:
        asyncio.run(service.ask("PROMPT-SECRET"))

    assert len(interactions.calls) == 3
    assert exc_info.value.status_code == 502
    assert secret not in str(exc_info.value)
    assert secret not in exc_info.value.public_detail
    assert "PROMPT-SECRET" not in caplog.text
    assert secret not in caplog.text


def test_429_response_is_retried_and_maps_to_safe_rate_limit():
    interactions = FakeInteractions(
        lambda kwargs, call_number: (
            rate_limit_error()
            if call_number < 3
            else FakeInteraction(structured_text("Recovered from 429."))
        )
    )
    delays = []
    service = make_service(
        interactions,
        max_retries=2,
        backoff_base_seconds=0.0,
        backoff_max_seconds=0.0,
        sleep=delays.append,
    )

    answer = asyncio.run(service.ask("question"))

    assert answer.answer == "Recovered from 429."
    assert len(interactions.calls) == 3
    assert len(delays) == 2


def test_429_exhaustion_is_safe_and_does_not_leak_provider_text():
    secret = "raw-429-secret"
    interactions = FakeInteractions(
        lambda kwargs, n: rate_limit_error(secret)
    )
    service = make_service(
        interactions,
        max_retries=2,
        backoff_base_seconds=0.0,
        backoff_max_seconds=0.0,
        sleep=lambda delay: None,
    )

    with pytest.raises(AIProviderRateLimited) as exc_info:
        asyncio.run(service.ask("question"))

    assert len(interactions.calls) == 3
    assert exc_info.value.status_code == 429
    assert secret not in str(exc_info.value)
    assert secret not in exc_info.value.public_detail


@pytest.mark.parametrize(
    ("error_factory", "expected_error"),
    [
        (bad_request_error, AIProviderUnavailable),
        (validation_error, AIProviderResponseError),
    ],
)
def test_permanent_4xx_and_validation_errors_are_not_retried(
    error_factory,
    expected_error,
):
    interactions = FakeInteractions(lambda kwargs, n: error_factory())
    delays = []
    service = make_service(
        interactions,
        max_retries=2,
        sleep=delays.append,
    )

    with pytest.raises(expected_error):
        asyncio.run(service.ask("question"))

    assert len(interactions.calls) == 1
    assert delays == []


def test_fallback_model_is_used_and_metrics_record_actual_model_and_usage():
    usage = SimpleNamespace(
        total_input_tokens=120,
        total_output_tokens=30,
        total_tokens=150,
    )
    interactions = FakeInteractions(
        lambda kwargs, call_number: (
            server_error()
            if call_number <= 3
            else FakeInteraction(
                structured_text("Fallback answer."),
                usage=usage,
            )
        )
    )
    delays = []
    service = make_service(
        interactions,
        model="primary-model",
        fallback_model="fallback-model",
        max_retries=2,
        backoff_base_seconds=0.0,
        backoff_max_seconds=0.0,
        sleep=delays.append,
    )

    result = asyncio.run(
        service.ask_grounded(
            "What is the fact?",
            [SimpleNamespace(text="Fact one.")],
        )
    )

    assert result.answer.answer == "Fallback answer."
    assert [call["model"] for call in interactions.calls] == [
        "primary-model",
        "primary-model",
        "primary-model",
        "fallback-model",
    ]
    assert result.metrics is not None
    assert result.metrics.model_name == "fallback-model"
    assert result.metrics.prompt_tokens == 120
    assert result.metrics.completion_tokens == 30
    assert result.metrics.total_tokens == 150


def test_primary_success_metrics_record_primary_model():
    usage = SimpleNamespace(
        total_input_tokens=10,
        total_output_tokens=5,
        total_tokens=15,
    )
    interactions = FakeInteractions(
        lambda kwargs, n: FakeInteraction(
            structured_text("Primary answer."),
            usage=usage,
        )
    )
    service = make_service(
        interactions,
        model="primary-model",
        fallback_model="fallback-model",
    )

    result = asyncio.run(
        service.ask_grounded(
            "What is the fact?",
            [SimpleNamespace(text="Fact one.")],
        )
    )

    assert len(interactions.calls) == 1
    assert interactions.calls[0]["model"] == "primary-model"
    assert result.metrics is not None
    assert result.metrics.model_name == "primary-model"
    assert result.metrics.total_tokens == 15


def test_stream_fallback_records_fallback_model_and_tokens():
    usage = SimpleNamespace(
        total_input_tokens=40,
        total_output_tokens=10,
        total_tokens=50,
    )
    interactions = FakeInteractions(
        lambda kwargs, call_number: (
            server_error()
            if call_number == 1
            else FakeEventStream(
                [
                    text_event("Streamed fallback."),
                    completed_event(usage=usage),
                ]
            )
        )
    )
    service = make_service(
        interactions,
        model="primary-model",
        fallback_model="fallback-model",
        max_retries=0,
        sleep=lambda delay: None,
    )

    async def scenario():
        stream = await service.ask_grounded_stream(
            "What is the fact?",
            [SimpleNamespace(text="Fact one.")],
        )
        chunks = [chunk async for chunk in stream]
        return stream, chunks

    stream, chunks = asyncio.run(scenario())

    assert chunks == ["Streamed fallback."]
    assert [call["model"] for call in interactions.calls] == [
        "primary-model",
        "fallback-model",
    ]
    assert "stream" in interactions.calls[1]
    assert stream.metrics is not None
    assert stream.metrics.model_name == "fallback-model"
    assert stream.metrics.prompt_tokens == 40
    assert stream.metrics.completion_tokens == 10
    assert stream.metrics.total_tokens == 50


def test_stream_midstream_failure_is_safe_and_closes_stream():
    secret = "provider-stream-internal-secret"
    provider_stream = FakeEventStream(
        [text_event("Partial ")],
        error=RuntimeError(secret),
    )
    interactions = FakeInteractions(lambda kwargs, n: provider_stream)
    service = make_service(interactions, max_retries=0)

    async def scenario():
        stream = await service.ask_grounded_stream(
            "What is the fact?",
            [SimpleNamespace(text="Fact one.")],
        )
        received = []
        with pytest.raises(AIProviderUnavailable) as exc_info:
            async for chunk in stream:
                received.append(chunk)
        return received, exc_info.value

    received, error = asyncio.run(scenario())

    assert received == ["Partial "]
    assert error.status_code == 502
    assert secret not in str(error)
    assert secret not in error.public_detail
    assert provider_stream.closed == 1


def test_circuit_opens_after_five_failures_and_returns_controlled_503(caplog):
    interactions = FakeInteractions(lambda kwargs, n: server_error())
    service = make_service(
        interactions,
        max_retries=0,
        circuit_failure_threshold=5,
        circuit_reset_seconds=60.0,
        sleep=lambda delay: None,
    )

    for _ in range(5):
        with pytest.raises(AIProviderUnavailable):
            asyncio.run(service.ask("question"))

    assert len(interactions.calls) == 5
    assert service._circuit_breaker.state == "open"

    with pytest.raises(AIProviderCircuitOpen) as exc_info:
        asyncio.run(service.ask("question"))

    assert len(interactions.calls) == 5
    assert exc_info.value.status_code == 503
    assert exc_info.value.public_detail == "AI service temporarily unavailable"
    assert "provider-internal-secret-detail" not in str(exc_info.value)
    assert "provider-internal-secret-detail" not in caplog.text


def test_circuit_allows_recovery_probe_only_after_reset_window():
    now = [1000.0]
    breaker = CircuitBreaker(
        failure_threshold=5,
        reset_timeout_seconds=60.0,
        clock=lambda: now[0],
    )
    should_fail = [True]

    def handler(kwargs, call_number):
        if should_fail[0]:
            return server_error()
        return FakeInteraction(structured_text("Recovered."))

    interactions = FakeInteractions(handler)
    service = make_service(
        interactions,
        max_retries=0,
        circuit_breaker=breaker,
    )

    for _ in range(5):
        with pytest.raises(AIProviderUnavailable):
            asyncio.run(service.ask("question"))
    assert breaker.state == "open"

    now[0] += 59.0
    with pytest.raises(AIProviderCircuitOpen):
        asyncio.run(service.ask("question"))
    assert len(interactions.calls) == 5

    should_fail[0] = False
    now[0] += 1.0
    answer = asyncio.run(service.ask("question"))

    assert answer.answer == "Recovered."
    assert len(interactions.calls) == 6
    assert breaker.state == "closed"
    assert breaker.consecutive_failures == 0


def test_failed_recovery_probe_reopens_circuit_for_another_reset_window():
    now = [500.0]
    breaker = CircuitBreaker(
        failure_threshold=2,
        reset_timeout_seconds=60.0,
        clock=lambda: now[0],
    )
    interactions = FakeInteractions(lambda kwargs, n: server_error())
    service = make_service(
        interactions,
        max_retries=0,
        circuit_breaker=breaker,
    )

    for _ in range(2):
        with pytest.raises(AIProviderUnavailable):
            asyncio.run(service.ask("question"))
    assert breaker.state == "open"

    now[0] += 60.0
    with pytest.raises(AIProviderUnavailable):
        asyncio.run(service.ask("question"))
    assert breaker.state == "open"
    assert len(interactions.calls) == 3

    now[0] += 59.0
    with pytest.raises(AIProviderCircuitOpen):
        asyncio.run(service.ask("question"))
    assert len(interactions.calls) == 3


def test_successful_provider_response_resets_failure_count():
    def handler(kwargs, call_number):
        if call_number == 5:
            return FakeInteraction(structured_text("Success."))
        return server_error()

    interactions = FakeInteractions(handler)
    service = make_service(
        interactions,
        max_retries=0,
        circuit_failure_threshold=5,
        circuit_reset_seconds=60.0,
    )

    for _ in range(4):
        with pytest.raises(AIProviderUnavailable):
            asyncio.run(service.ask("question"))
    assert service._circuit_breaker.consecutive_failures == 4
    assert service._circuit_breaker.state == "closed"

    answer = asyncio.run(service.ask("question"))
    assert answer.answer == "Success."
    assert service._circuit_breaker.consecutive_failures == 0

    for _ in range(4):
        with pytest.raises(AIProviderUnavailable):
            asyncio.run(service.ask("question"))

    assert service._circuit_breaker.consecutive_failures == 4
    assert service._circuit_breaker.state == "closed"

    with pytest.raises(AIProviderUnavailable):
        asyncio.run(service.ask("question"))
    assert service._circuit_breaker.state == "open"


def test_circuit_breaker_allows_only_one_concurrent_recovery_probe():
    now = [100.0]
    breaker = CircuitBreaker(
        failure_threshold=5,
        reset_timeout_seconds=60.0,
        clock=lambda: now[0],
    )
    for _ in range(5):
        breaker.record_failure()
    assert breaker.state == "open"

    now[0] += 60.0
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(lambda _: breaker.allow_request(), range(64)))

    assert sum(results) == 1
    assert breaker.state == "half_open"


def test_circuit_breaker_failure_counting_is_thread_safe():
    breaker = CircuitBreaker(failure_threshold=5, reset_timeout_seconds=60.0)
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(lambda _: breaker.record_failure(), range(32)))

    assert breaker.state == "open"
    assert breaker.consecutive_failures >= 5


def test_resilience_config_is_environment_driven_with_safe_defaults(
    monkeypatch,
):
    for name in (
        "TASKFLOW_LLM_TIMEOUT_SECONDS",
        "TASKFLOW_LLM_MAX_RETRIES",
        "TASKFLOW_LLM_BACKOFF_BASE_SECONDS",
        "TASKFLOW_LLM_BACKOFF_MAX_SECONDS",
        "TASKFLOW_LLM_CIRCUIT_FAILURE_THRESHOLD",
        "TASKFLOW_LLM_CIRCUIT_RESET_SECONDS",
        "GEMINI_FALLBACK_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)

    defaults = load_resilience_config()
    assert defaults.timeout_seconds == DEFAULT_TIMEOUT_SECONDS == 20.0
    assert defaults.max_retries == DEFAULT_MAX_RETRIES == 2
    assert defaults.backoff_base_seconds == DEFAULT_BACKOFF_BASE_SECONDS
    assert defaults.backoff_max_seconds == DEFAULT_BACKOFF_MAX_SECONDS
    assert defaults.circuit_failure_threshold == DEFAULT_CIRCUIT_FAILURE_THRESHOLD == 5
    assert defaults.circuit_reset_seconds == DEFAULT_CIRCUIT_RESET_SECONDS == 60.0
    assert defaults.fallback_model is None

    monkeypatch.setenv("TASKFLOW_LLM_TIMEOUT_SECONDS", "3.5")
    monkeypatch.setenv("TASKFLOW_LLM_MAX_RETRIES", "4")
    monkeypatch.setenv("TASKFLOW_LLM_BACKOFF_BASE_SECONDS", "0.25")
    monkeypatch.setenv("TASKFLOW_LLM_BACKOFF_MAX_SECONDS", "2")
    monkeypatch.setenv("TASKFLOW_LLM_CIRCUIT_FAILURE_THRESHOLD", "7")
    monkeypatch.setenv("TASKFLOW_LLM_CIRCUIT_RESET_SECONDS", "15")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "configured-fallback")

    configured = load_resilience_config()
    assert configured.timeout_seconds == 3.5
    assert configured.max_retries == 4
    assert configured.backoff_base_seconds == 0.25
    assert configured.backoff_max_seconds == 2.0
    assert configured.circuit_failure_threshold == 7
    assert configured.circuit_reset_seconds == 15.0
    assert configured.fallback_model == "configured-fallback"


def test_get_ai_service_does_not_invent_a_fallback_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    for name in (
        "TASKFLOW_LLM_TIMEOUT_SECONDS",
        "TASKFLOW_LLM_MAX_RETRIES",
        "TASKFLOW_LLM_BACKOFF_BASE_SECONDS",
        "TASKFLOW_LLM_BACKOFF_MAX_SECONDS",
        "TASKFLOW_LLM_CIRCUIT_FAILURE_THRESHOLD",
        "TASKFLOW_LLM_CIRCUIT_RESET_SECONDS",
        "GEMINI_FALLBACK_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)

    service = get_ai_service()

    assert service.model == "test-model"
    assert service.fallback_model is None
