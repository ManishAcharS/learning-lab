"""Resilient provider client for LLM calls.

This module adds one focused resilience layer around the existing Gemini
Interactions API client without introducing another provider SDK:

* every provider attempt is bounded by a configurable timeout (20 seconds by
  default);
* transient failures (timeouts, HTTP 429, and HTTP 5xx) are retried up to two
  times with exponential backoff and jitter;
* an optional, explicitly configured fallback model is tried after primary
  attempts are exhausted (no model name is invented);
* a process-local circuit breaker opens after five consecutive failed provider
  operations and rejects calls with a safe 503 for 60 seconds before allowing
  one recovery probe;
* provider exceptions become safe domain errors and never expose raw provider
  messages, keys, or request details.

The existing ``AIService`` keeps prompt construction, structured-output
validation, safety checks, usage extraction, and route error mapping unchanged.
"""

from __future__ import annotations

import asyncio
import math
import os
import random
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx2
from google.genai import _interactions_errors as interaction_errors

from observability import current_request_id, get_logger

logger = get_logger()

# Provider/error classes live here so the resilient client can map failures
# without importing the higher-level service module. ``ai_service`` re-exports
# them to preserve its existing public API.
class AIServiceError(Exception):
    """Base class for safe, user-facing AI failures."""

    status_code = 502
    public_detail = "AI service unavailable"


class AIServiceNotConfigured(AIServiceError):
    """Raised before any provider call when the API key is absent."""

    status_code = 503
    public_detail = "AI service is not configured"


class AIProviderTimeout(AIServiceError):
    """The provider did not answer within the configured timeout."""

    status_code = 504
    public_detail = "AI service timed out"


class AIProviderRateLimited(AIServiceError):
    """The provider rejected the request because of its own rate limit."""

    status_code = 429
    public_detail = "AI service rate limit exceeded"


class AIProviderAuthenticationFailed(AIServiceError):
    """The configured provider credentials were rejected."""

    status_code = 502
    public_detail = "AI service unavailable"


class AIProviderUnavailable(AIServiceError):
    """The provider could not be reached or returned an error status."""

    status_code = 502
    public_detail = "AI service unavailable"


class AIProviderResponseError(AIServiceError):
    """The provider answered successfully but without usable text."""

    status_code = 502
    public_detail = "AI service returned an invalid response"


class AIProviderCircuitOpen(AIServiceError):
    """The local circuit breaker is open after repeated provider failures."""

    status_code = 503
    public_detail = "AI service temporarily unavailable"


class AIStructuredOutputError(AIProviderResponseError):
    """The provider answered, but not with the required JSON document."""


DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_BACKOFF_BASE_SECONDS = 0.5
DEFAULT_BACKOFF_MAX_SECONDS = 8.0
DEFAULT_CIRCUIT_FAILURE_THRESHOLD = 5
DEFAULT_CIRCUIT_RESET_SECONDS = 60.0

LLM_TIMEOUT_ENV_VAR = "TASKFLOW_LLM_TIMEOUT_SECONDS"
LLM_MAX_RETRIES_ENV_VAR = "TASKFLOW_LLM_MAX_RETRIES"
LLM_BACKOFF_BASE_ENV_VAR = "TASKFLOW_LLM_BACKOFF_BASE_SECONDS"
LLM_BACKOFF_MAX_ENV_VAR = "TASKFLOW_LLM_BACKOFF_MAX_SECONDS"
LLM_CIRCUIT_FAILURE_THRESHOLD_ENV_VAR = (
    "TASKFLOW_LLM_CIRCUIT_FAILURE_THRESHOLD"
)
LLM_CIRCUIT_RESET_ENV_VAR = "TASKFLOW_LLM_CIRCUIT_RESET_SECONDS"
GEMINI_FALLBACK_MODEL_ENV_VAR = "GEMINI_FALLBACK_MODEL"


class _InvalidStreamResponse(Exception):
    """Internal marker for a provider stream response without an iterator."""


@dataclass(frozen=True, slots=True)
class LLMResilienceConfig:
    """Configurable timeout, retry, fallback, and circuit settings."""

    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS
    backoff_max_seconds: float = DEFAULT_BACKOFF_MAX_SECONDS
    fallback_model: str | None = None
    circuit_failure_threshold: int = DEFAULT_CIRCUIT_FAILURE_THRESHOLD
    circuit_reset_seconds: float = DEFAULT_CIRCUIT_RESET_SECONDS


def _env_float(
    name: str,
    default: float,
    *,
    allow_zero: bool = False,
) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    minimum_ok = value >= 0 if allow_zero else value > 0
    if not math.isfinite(value) or not minimum_ok:
        logger.warning(
            "llm.config_invalid variable=%s reason=invalid_number",
            name,
            extra={"llm_config_outcome": "invalid_number"},
        )
        return default
    return value


def _env_int(name: str, default: int, *, minimum: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = minimum - 1
    if value < minimum:
        logger.warning(
            "llm.config_invalid variable=%s reason=invalid_integer",
            name,
            extra={"llm_config_outcome": "invalid_integer"},
        )
        return default
    return value


def load_resilience_config() -> LLMResilienceConfig:
    """Read resilience settings from the environment with safe defaults."""
    timeout = _env_float(LLM_TIMEOUT_ENV_VAR, DEFAULT_TIMEOUT_SECONDS)
    max_retries = _env_int(LLM_MAX_RETRIES_ENV_VAR, DEFAULT_MAX_RETRIES, minimum=0)
    backoff_base = _env_float(
        LLM_BACKOFF_BASE_ENV_VAR,
        DEFAULT_BACKOFF_BASE_SECONDS,
        allow_zero=True,
    )
    backoff_max = _env_float(
        LLM_BACKOFF_MAX_ENV_VAR,
        DEFAULT_BACKOFF_MAX_SECONDS,
        allow_zero=True,
    )
    if backoff_max < backoff_base:
        backoff_max = backoff_base
    fallback = os.getenv(GEMINI_FALLBACK_MODEL_ENV_VAR, "").strip() or None
    threshold = _env_int(
        LLM_CIRCUIT_FAILURE_THRESHOLD_ENV_VAR,
        DEFAULT_CIRCUIT_FAILURE_THRESHOLD,
        minimum=1,
    )
    reset_seconds = _env_float(
        LLM_CIRCUIT_RESET_ENV_VAR,
        DEFAULT_CIRCUIT_RESET_SECONDS,
    )
    return LLMResilienceConfig(
        timeout_seconds=timeout,
        max_retries=max_retries,
        backoff_base_seconds=backoff_base,
        backoff_max_seconds=backoff_max,
        fallback_model=fallback,
        circuit_failure_threshold=threshold,
        circuit_reset_seconds=reset_seconds,
    )


class CircuitBreaker:
    """Concurrency-safe closed/open/half-open circuit breaker.

    Five consecutive failed provider operations open the breaker for 60
    seconds. While open, calls fail fast with :class:`AIProviderCircuitOpen`.
    After the reset window one caller becomes the half-open recovery probe;
    concurrent callers remain rejected until the probe succeeds or fails.
    """

    def __init__(
        self,
        *,
        failure_threshold: int = DEFAULT_CIRCUIT_FAILURE_THRESHOLD,
        reset_timeout_seconds: float = DEFAULT_CIRCUIT_RESET_SECONDS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if reset_timeout_seconds <= 0:
            raise ValueError("reset_timeout_seconds must be positive")
        self._failure_threshold = failure_threshold
        self._reset_timeout = reset_timeout_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._state = "closed"
        self._consecutive_failures = 0
        self._opened_at: float | None = None

    def _now(self) -> float:
        # Resolve the clock on each call so tests can monkeypatch
        # ``time.monotonic`` even after the breaker has been constructed.
        return self._clock() if self._clock is not None else time.monotonic()

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._consecutive_failures

    def allow_request(self) -> bool:
        """Return whether a caller may attempt a provider operation now."""
        with self._lock:
            now = self._now()
            if self._state == "closed":
                return True
            if self._state == "half_open":
                return False
            # state == "open"
            if (
                self._opened_at is not None
                and now - self._opened_at >= self._reset_timeout
            ):
                self._state = "half_open"
                return True
            return False

    def record_success(self) -> None:
        """Close the breaker and clear the consecutive failure count."""
        with self._lock:
            self._state = "closed"
            self._consecutive_failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        """Record one failed provider operation and open when threshold hit."""
        with self._lock:
            now = self._now()
            if self._state == "half_open":
                self._state = "open"
                self._consecutive_failures = self._failure_threshold
                self._opened_at = now
                return
            if self._state == "open":
                # In-flight failures that finish after the breaker opened must
                # not keep extending the reset window.
                return
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._failure_threshold:
                self._state = "open"
                self._opened_at = now

    def cancel_probe(self) -> None:
        """Release a cancelled half-open probe without counting it as failure."""
        with self._lock:
            if self._state == "half_open":
                self._state = "open"
                # Make the probe immediately available to the next caller.
                self._opened_at = self._now() - self._reset_timeout


@dataclass(frozen=True, slots=True)
class LLMResult:
    """One successful provider call and the model that actually answered."""

    value: Any
    model_name: str
    latency_ms: int


class LLMClient:
    """Timeout, retry, fallback, and circuit-breaker wrapper for Gemini."""

    def __init__(
        self,
        client_factory: Callable[[], Any],
        *,
        primary_model: str,
        fallback_model: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
        backoff_max_seconds: float = DEFAULT_BACKOFF_MAX_SECONDS,
        circuit_failure_threshold: int = DEFAULT_CIRCUIT_FAILURE_THRESHOLD,
        circuit_reset_seconds: float = DEFAULT_CIRCUIT_RESET_SECONDS,
        circuit_breaker: CircuitBreaker | None = None,
        sleep: Callable[[float], Awaitable[Any] | Any] | None = None,
    ) -> None:
        if timeout <= 0 or not math.isfinite(timeout):
            raise ValueError("timeout must be a positive finite number")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if backoff_base_seconds < 0 or backoff_max_seconds < backoff_base_seconds:
            raise ValueError("backoff settings must be non-negative and ordered")
        self._client_factory = client_factory
        self._primary_model = primary_model
        normalized_fallback = (fallback_model or "").strip() or None
        if normalized_fallback == primary_model:
            normalized_fallback = None
        self._fallback_model = normalized_fallback
        self._timeout = timeout
        self._max_retries = max_retries
        self._backoff_base = backoff_base_seconds
        self._backoff_max = backoff_max_seconds
        self._breaker = circuit_breaker or CircuitBreaker(
            failure_threshold=circuit_failure_threshold,
            reset_timeout_seconds=circuit_reset_seconds,
        )
        self._sleep = sleep

    @property
    def primary_model(self) -> str:
        return self._primary_model

    @property
    def fallback_model(self) -> str | None:
        return self._fallback_model

    @property
    def circuit_breaker(self) -> CircuitBreaker:
        return self._breaker

    def _candidate_models(self) -> tuple[str, ...]:
        if self._fallback_model:
            return (self._primary_model, self._fallback_model)
        return (self._primary_model,)

    async def _sleep_for(self, delay: float) -> None:
        if self._sleep is not None:
            result = self._sleep(delay)
            if isinstance(result, Awaitable) or hasattr(result, "__await__"):
                await result
            return
        await asyncio.sleep(delay)

    def _backoff_delay(self, retry_number: int) -> float:
        """Exponential backoff with multiplicative jitter for retry N (1-based)."""
        exponential = self._backoff_base * (2 ** (retry_number - 1))
        capped = min(self._backoff_max, exponential)
        return capped * random.uniform(0.5, 1.0)

    def _classify_exception(
        self,
        exc: BaseException,
    ) -> tuple[AIServiceError, str, bool, bool]:
        """Return safe error, log outcome, retryable, fallbackable flags."""
        if isinstance(exc, _InvalidStreamResponse):
            return AIProviderResponseError(), "invalid_response", False, False
        if isinstance(exc, AIProviderCircuitOpen):
            return exc, "circuit_open", False, False
        if isinstance(
            exc,
            (httpx2.TimeoutException, interaction_errors.APITimeoutError, TimeoutError),
        ):
            return AIProviderTimeout(), "timeout", True, True
        # Connection errors use the fallback model when one is configured, but
        # are not retried against the same endpoint.
        if isinstance(
            exc,
            (httpx2.ConnectError, interaction_errors.APIConnectionError),
        ):
            return AIProviderUnavailable(), "connection", False, True
        if isinstance(
            exc,
            (
                interaction_errors.AuthenticationError,
                interaction_errors.PermissionDeniedError,
            ),
        ):
            return AIProviderAuthenticationFailed(), "authentication", False, False
        if isinstance(exc, interaction_errors.RateLimitError):
            return AIProviderRateLimited(), "rate_limit", True, True
        if isinstance(exc, interaction_errors.APIResponseValidationError):
            return AIProviderResponseError(), "invalid_response", False, False
        if isinstance(exc, interaction_errors.APIStatusError):
            status_code = getattr(exc, "status_code", None)
            if status_code == 429:
                return AIProviderRateLimited(), "rate_limit", True, True
            if isinstance(status_code, int) and status_code >= 500:
                return AIProviderUnavailable(), "provider_status", True, True
            return AIProviderUnavailable(), "provider_status", False, False
        if isinstance(exc, interaction_errors.APIError):
            return AIProviderUnavailable(), "provider_error", False, False
        if isinstance(exc, httpx2.HTTPStatusError):
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code == 429:
                return AIProviderRateLimited(), "rate_limit", True, True
            if isinstance(status_code, int) and status_code >= 500:
                return AIProviderUnavailable(), "provider_status", True, True
            return AIProviderUnavailable(), "provider_status", False, False
        return AIProviderUnavailable(), "provider_error", False, False

    def log_failure(
        self,
        model_name: str,
        outcome: str,
        started_at: float,
        exc: BaseException | None = None,
    ) -> None:
        """Log safe metadata only; never log provider text or user content."""
        status_code = getattr(exc, "status_code", None) if exc else None
        if status_code is None and exc is not None:
            status_code = getattr(exc, "code", None)
        logger.error(
            "ai.request failed request_id=%s model=%s outcome=%s "
            "status_code=%s duration_ms=%s error_type=%s",
            current_request_id() or "-",
            model_name,
            outcome,
            status_code if status_code is not None else "-",
            round((time.perf_counter() - started_at) * 1000, 2),
            type(exc).__name__ if exc else outcome,
            extra={"ai_model": model_name, "ai_outcome": outcome},
        )

    async def _execute(
        self,
        operation: Callable[[str], Awaitable[Any]],
    ) -> LLMResult:
        if not self._breaker.allow_request():
            self.log_failure(self._primary_model, "circuit_open", time.perf_counter())
            raise AIProviderCircuitOpen()

        models = self._candidate_models()
        last_error: AIServiceError | None = None
        for model_index, model_name in enumerate(models):
            for attempt in range(self._max_retries + 1):
                if attempt > 0:
                    await self._sleep_for(self._backoff_delay(attempt))
                started_at = time.perf_counter()
                try:
                    value = await asyncio.wait_for(
                        operation(model_name),
                        timeout=self._timeout,
                    )
                except asyncio.CancelledError:
                    self._breaker.cancel_probe()
                    raise
                except AIServiceNotConfigured:
                    self._breaker.cancel_probe()
                    raise
                except BaseException as exc:
                    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                        raise
                    (
                        safe_error,
                        outcome,
                        retryable,
                        fallbackable,
                    ) = self._classify_exception(exc)
                    self.log_failure(model_name, outcome, started_at, exc)
                    last_error = safe_error
                    if retryable and attempt < self._max_retries:
                        continue
                    if (
                        fallbackable
                        and model_index == 0
                        and len(models) > 1
                    ):
                        break
                    self._breaker.record_failure()
                    raise safe_error from None
                else:
                    self._breaker.record_success()
                    latency_ms = max(
                        0,
                        int(round((time.perf_counter() - started_at) * 1000)),
                    )
                    return LLMResult(
                        value=value,
                        model_name=model_name,
                        latency_ms=latency_ms,
                    )
        self._breaker.record_failure()
        raise last_error or AIProviderUnavailable()

    async def generate(
        self,
        *,
        system_instruction: str,
        user_input: str,
        response_format: Any,
        max_output_tokens: int,
    ) -> LLMResult:
        """Generate one structured provider response using the resilience layer."""

        async def operation(model_name: str) -> Any:
            client = self._client_factory()
            return await client.aio.interactions.create(
                model=model_name,
                system_instruction=system_instruction,
                input=user_input,
                generation_config={"max_output_tokens": max_output_tokens},
                response_format=response_format,
                store=False,
            )

        return await self._execute(operation)

    async def create_stream(
        self,
        *,
        system_instruction: str,
        user_input: str,
        max_output_tokens: int,
    ) -> LLMResult:
        """Start one provider stream using the same resilience policy."""

        async def operation(model_name: str) -> Any:
            client = self._client_factory()
            provider_stream = await client.aio.interactions.create(
                model=model_name,
                system_instruction=system_instruction,
                input=user_input,
                generation_config={"max_output_tokens": max_output_tokens},
                store=False,
                stream=True,
            )
            if not hasattr(provider_stream, "__aiter__"):
                raise _InvalidStreamResponse()
            return provider_stream

        return await self._execute(operation)


ResilientLLMClient = LLMClient


__all__ = [
    "AIProviderAuthenticationFailed",
    "AIProviderCircuitOpen",
    "AIProviderRateLimited",
    "AIProviderResponseError",
    "AIProviderTimeout",
    "AIProviderUnavailable",
    "AIServiceError",
    "AIServiceNotConfigured",
    "AIStructuredOutputError",
    "CircuitBreaker",
    "DEFAULT_BACKOFF_BASE_SECONDS",
    "DEFAULT_BACKOFF_MAX_SECONDS",
    "DEFAULT_CIRCUIT_FAILURE_THRESHOLD",
    "DEFAULT_CIRCUIT_RESET_SECONDS",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_TIMEOUT_SECONDS",
    "GEMINI_FALLBACK_MODEL_ENV_VAR",
    "LLMClient",
    "LLMResilienceConfig",
    "LLMResult",
    "ResilientLLMClient",
    "load_resilience_config",
]
