"""Batched, cached document-chunk embeddings for TaskFlow.

This module is the embedding step of the document pipeline. It accepts the
immutable chunks produced by :mod:`text_chunking`, asks the existing Gemini
provider for vector embeddings, and returns one embedding per input chunk in the
original order.

Design notes
------------

- Provider configuration is reused: the service reads the same
  ``GEMINI_API_KEY`` as :mod:`ai_service`. Only the embedding model name has its
  own environment variable (``GEMINI_EMBEDDING_MODEL``); the chat model is never
  read or changed here.
- Uncached chunk texts are sent in batches of at most 64. Two hundred unique
  uncached chunks therefore make exactly four provider calls.
- Embeddings are cached in-process by the SHA-256 hex digest of the exact chunk
  text. Duplicate text within a request, and repeated requests, reuse the cached
  vector without another provider call. The cache stores only the digest and
  the vector, never the source text.
- The cache lives for the lifetime of the service instance (normally the
  process). It is not persisted, is not shared between processes, and has no
  eviction; a restart starts cold.
- Retries are implemented here rather than by the SDK. The client is created
  with SDK retries disabled, and this module retries HTTP 429 and transient 5xx
  responses with bounded exponential backoff. Permanent 4xx responses are not
  retried.
- ``sleep`` is injectable so tests can assert backoff without waiting.
- Incomplete, truncated, or malformed provider responses raise a safe domain
  error. No partial result is ever returned.

Logs contain only batch/chunk counts, durations, and coarse outcomes. Prompts,
chunk text, vectors, API keys, and raw provider responses are never logged.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import threading
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import httpx2
from google.genai import Client, errors, types

from embedding_config import DEFAULT_EMBEDDING_MODEL
from observability import get_logger
from text_chunking import TextChunk

logger = get_logger()

# Same credential variable used by ai_service. No additional API key is added.
GEMINI_API_KEY_ENV_VAR = "GEMINI_API_KEY"
EMBEDDING_MODEL_ENV_VAR = "GEMINI_EMBEDDING_MODEL"

DEFAULT_BATCH_SIZE = 64
MAX_BATCH_SIZE = 64
DEFAULT_TIMEOUT_SECONDS = 20.0

DEFAULT_MAX_ATTEMPTS = 4
DEFAULT_RETRY_BASE_DELAY = 0.5
DEFAULT_RETRY_MAX_DELAY = 8.0

# Document chunks are stored with the document task type; search questions use
# the query task type so the provider optimizes each side of the comparison.
EMBEDDING_TASK_TYPE = "RETRIEVAL_DOCUMENT"
EMBEDDING_QUERY_TASK_TYPE = "RETRIEVAL_QUERY"

Sleep = Callable[[float], Awaitable[None]]


class EmbeddingServiceError(Exception):
    """Base class for safe, user-facing embedding failures."""

    status_code = 502
    public_detail = "Embedding service unavailable"


class EmbeddingServiceNotConfigured(EmbeddingServiceError):
    """Raised before any provider call when the API key is absent."""

    status_code = 503
    public_detail = "Embedding service is not configured"


class EmbeddingProviderError(EmbeddingServiceError):
    """The provider could not produce embeddings after bounded retries."""


class EmbeddingAuthenticationError(EmbeddingServiceError):
    """The configured provider credentials were rejected."""


class EmbeddingResponseError(EmbeddingServiceError):
    """The provider answered successfully but without usable vectors."""

    public_detail = "Embedding service returned an invalid response"


class InvalidEmbeddingInput(ValueError):
    """The supplied chunks violate the embedding input contract."""


class InvalidEmbeddingConfiguration(ValueError):
    """The service was constructed with an invalid setting."""


@dataclass(frozen=True, slots=True)
class ChunkEmbedding:
    """One chunk's embedding, associated by document and chunk index.

    The source text is intentionally not copied here; callers already have the
    original :class:`~text_chunking.TextChunk`.
    """

    document_id: str
    chunk_index: int
    embedding: tuple[float, ...]


def _validate_configuration(
    *,
    batch_size: int,
    max_attempts: int,
    retry_base_delay: float,
    retry_max_delay: float,
    timeout: float,
) -> None:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise InvalidEmbeddingConfiguration("batch_size must be an integer")
    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise InvalidEmbeddingConfiguration(
            f"batch_size must be between 1 and {MAX_BATCH_SIZE}"
        )
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int):
        raise InvalidEmbeddingConfiguration("max_attempts must be an integer")
    if max_attempts < 1:
        raise InvalidEmbeddingConfiguration("max_attempts must be at least 1")
    if retry_base_delay < 0 or retry_max_delay < 0:
        raise InvalidEmbeddingConfiguration("retry delays must be non-negative")
    if retry_max_delay < retry_base_delay:
        raise InvalidEmbeddingConfiguration(
            "retry_max_delay must be at least retry_base_delay"
        )
    if timeout <= 0:
        raise InvalidEmbeddingConfiguration("timeout must be positive")


def _text_digest(text: str) -> str:
    """Return the SHA-256 hex digest of the exact UTF-8 chunk text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_retryable(exc: BaseException) -> bool:
    """Whether an exception represents a transient provider/transport failure."""
    if isinstance(exc, errors.APIError):
        return exc.code == 429 or 500 <= exc.code < 600
    return isinstance(exc, (httpx2.TimeoutException, httpx2.ConnectError))


def _is_authentication_failure(exc: BaseException) -> bool:
    return isinstance(exc, errors.APIError) and exc.code in {401, 403}


class EmbeddingService:
    """Reusable, batched and cached wrapper around Gemini embeddings."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_EMBEDDING_MODEL,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
        retry_max_delay: float = DEFAULT_RETRY_MAX_DELAY,
        sleep: Sleep | None = None,
        client: Client | None = None,
    ) -> None:
        _validate_configuration(
            batch_size=batch_size,
            max_attempts=max_attempts,
            retry_base_delay=retry_base_delay,
            retry_max_delay=retry_max_delay,
            timeout=timeout,
        )

        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._batch_size = batch_size
        self._max_attempts = max_attempts
        self._retry_base_delay = retry_base_delay
        self._retry_max_delay = retry_max_delay
        self._sleep: Sleep = sleep or asyncio.sleep
        self._client = client
        self._cache: dict[str, tuple[float, ...]] = {}
        self._cache_lock = threading.Lock()

    @property
    def model(self) -> str:
        """The configured embedding model name."""
        return self._model

    @property
    def is_configured(self) -> bool:
        """Whether an API key is present, without exposing the key itself."""
        return bool(self._api_key)

    @property
    def cache_size(self) -> int:
        """Number of cached text digests."""
        with self._cache_lock:
            return len(self._cache)

    def clear_cache(self) -> None:
        """Drop every cached embedding. Useful for tests and long-lived workers."""
        with self._cache_lock:
            self._cache.clear()

    def _get_client(self) -> Client:
        """Create the provider client once per service instance, on demand."""
        if not self._api_key:
            raise EmbeddingServiceNotConfigured()
        if self._client is None:
            self._client = Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(
                    # HttpOptions.timeout is expressed in milliseconds.
                    timeout=int(self._timeout * 1000),
                    # This module owns retry/backoff, so the SDK makes one attempt.
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        return self._client

    async def embed_chunks(
        self, chunks: Iterable[TextChunk]
    ) -> list[ChunkEmbedding]:
        """Embed chunks and return results in the exact input order.

        Chunk text is deduplicated by SHA-256 within the request and across
        calls. Only unique, uncached texts are sent to the provider, in batches
        of at most 64. An empty input makes no provider calls.
        """
        prepared = self._prepare(chunks)
        if not prepared:
            return []

        # Preserve first-seen order while collecting unique uncached texts.
        pending: dict[str, str] = {}
        with self._cache_lock:
            for _, digest, text in prepared:
                if digest not in self._cache and digest not in pending:
                    pending[digest] = text

        if pending:
            items = list(pending.items())
            started_at = time.perf_counter()
            batch_count = 0
            for offset in range(0, len(items), self._batch_size):
                batch = items[offset : offset + self._batch_size]
                vectors = await self._embed_batch([text for _, text in batch])
                batch_count += 1
                # Cache only after the whole batch is validated. If a later
                # batch fails, earlier successful (paid) results stay cached,
                # but no partial result is returned to the caller.
                with self._cache_lock:
                    for (digest, _), vector in zip(batch, vectors):
                        self._cache[digest] = vector

            logger.info(
                "embedding.request completed model=%s chunks=%s batches=%s "
                "duration_ms=%s",
                self._model,
                len(prepared),
                batch_count,
                round((time.perf_counter() - started_at) * 1000, 2),
                extra={"embedding_model": self._model, "embedding_outcome": "completed"},
            )

        return self._build_results(prepared)

    async def embed_query(self, text: str) -> tuple[float, ...]:
        """Embed one search question with the provider's query task type.

        The question is not cached: a single query runs once per request, and
        keeping query vectors out of the chunk cache avoids mixing the
        ``RETRIEVAL_QUERY`` and ``RETRIEVAL_DOCUMENT`` task types. The caller is
        responsible for checking the vector width against the stored schema.
        """
        if not isinstance(text, str) or not text.strip():
            raise InvalidEmbeddingInput("query text must be a non-blank string")

        vectors = await self._embed_batch(
            [text],
            task_type=EMBEDDING_QUERY_TASK_TYPE,
        )
        return vectors[0]

    def _prepare(
        self, chunks: Iterable[TextChunk]
    ) -> list[tuple[TextChunk, str, str]]:
        """Validate chunks and compute their exact-text digests."""
        prepared: list[tuple[TextChunk, str, str]] = []
        for chunk in chunks:
            if not isinstance(chunk, TextChunk):
                raise InvalidEmbeddingInput("chunks must be TextChunk instances")
            if not isinstance(chunk.document_id, str) or not chunk.document_id:
                raise InvalidEmbeddingInput("chunk.document_id must be a non-empty string")
            if (
                isinstance(chunk.chunk_index, bool)
                or not isinstance(chunk.chunk_index, int)
                or chunk.chunk_index < 0
            ):
                raise InvalidEmbeddingInput(
                    "chunk.chunk_index must be a non-negative integer"
                )
            if not isinstance(chunk.text, str) or not chunk.text.strip():
                raise InvalidEmbeddingInput("chunk.text must be non-blank text")
            prepared.append((chunk, _text_digest(chunk.text), chunk.text))
        return prepared

    async def _embed_batch(
        self,
        texts: Sequence[str],
        *,
        task_type: str = EMBEDDING_TASK_TYPE,
    ) -> list[tuple[float, ...]]:
        """Embed one batch with bounded retries and response validation."""
        client = self._get_client()
        attempts = 0

        while True:
            attempts += 1
            try:
                response = await client.aio.models.embed_content(
                    model=self._model,
                    contents=list(texts),
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - mapped to safe domain errors
                if _is_retryable(exc) and attempts < self._max_attempts:
                    delay = min(
                        self._retry_base_delay * (2 ** (attempts - 1)),
                        self._retry_max_delay,
                    )
                    logger.warning(
                        "embedding.request retrying outcome=%s attempts=%s",
                        "rate_limit" if getattr(exc, "code", None) == 429 else "transient",
                        attempts,
                    )
                    await self._sleep(delay)
                    continue

                self._log_failure(exc, attempts)
                if _is_authentication_failure(exc):
                    raise EmbeddingAuthenticationError() from None
                if _is_retryable(exc):
                    raise EmbeddingProviderError() from None
                if isinstance(exc, errors.APIError):
                    raise EmbeddingProviderError() from None
                if isinstance(exc, (httpx2.TimeoutException, httpx2.ConnectError)):
                    raise EmbeddingProviderError() from None
                raise

            return _extract_vectors(response, expected=len(texts))

    def _build_results(
        self, prepared: Sequence[tuple[TextChunk, str, str]]
    ) -> list[ChunkEmbedding]:
        results: list[ChunkEmbedding] = []
        dimension: int | None = None

        with self._cache_lock:
            cached = dict(self._cache)

        for chunk, digest, _ in prepared:
            vector = cached.get(digest)
            if vector is None:
                # Never return a partial result if the cache is unexpectedly
                # missing an entry.
                raise EmbeddingResponseError()
            if dimension is None:
                dimension = len(vector)
            elif len(vector) != dimension:
                raise EmbeddingResponseError()
            results.append(
                ChunkEmbedding(
                    document_id=chunk.document_id,
                    chunk_index=chunk.chunk_index,
                    embedding=vector,
                )
            )
        return results

    def _log_failure(self, exc: BaseException, attempts: int) -> None:
        code = getattr(exc, "code", None)
        outcome = (
            "rate_limit"
            if code == 429
            else "server_error"
            if isinstance(code, int) and 500 <= code < 600
            else "client_error"
            if isinstance(code, int) and 400 <= code < 500
            else "transport_error"
        )
        logger.error(
            "embedding.request failed outcome=%s status_code=%s attempts=%s "
            "error_type=%s",
            outcome,
            code if code is not None else "-",
            attempts,
            type(exc).__name__,
            extra={"embedding_outcome": outcome},
        )


def _extract_vectors(response: Any, *, expected: int) -> list[tuple[float, ...]]:
    """Validate a provider response and convert it to tuples of floats.

    The response must contain exactly one non-empty, finite, consistently sized
    vector per input text. Anything else is rejected as a whole so a mapping
    error can never reach the caller.
    """
    if getattr(response, "truncated", False):
        raise EmbeddingResponseError()

    embeddings = getattr(response, "embeddings", None)
    if not isinstance(embeddings, (list, tuple)) or len(embeddings) != expected:
        raise EmbeddingResponseError()

    vectors: list[tuple[float, ...]] = []
    dimension: int | None = None

    for item in embeddings:
        values = (
            item.get("values")
            if isinstance(item, dict)
            else getattr(item, "values", None)
        )
        if not isinstance(values, (list, tuple)) or not values:
            raise EmbeddingResponseError()

        vector: list[float] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EmbeddingResponseError()
            numeric = float(value)
            if not math.isfinite(numeric):
                raise EmbeddingResponseError()
            vector.append(numeric)

        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            raise EmbeddingResponseError()
        vectors.append(tuple(vector))

    return vectors


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Return the process-wide embedding service.

    Configuration is read once per process. Only the existing ``GEMINI_API_KEY``
    is used; the chat model configured for :class:`ai_service.AIService` is not
    read or modified.
    """
    api_key = os.getenv(GEMINI_API_KEY_ENV_VAR, "").strip()
    model = (
        os.getenv(EMBEDDING_MODEL_ENV_VAR, "").strip() or DEFAULT_EMBEDDING_MODEL
    )
    return EmbeddingService(api_key=api_key, model=model)
