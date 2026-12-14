"""Offline tests for the batched, cached embedding service.

Every test uses a fake provider client. No network request is made and no real
API key is required.
"""

import asyncio

import pytest
from google.genai import errors

import embedding_service
from embedding_service import (
    DEFAULT_BATCH_SIZE,
    ChunkEmbedding,
    EmbeddingAuthenticationError,
    EmbeddingProviderError,
    EmbeddingResponseError,
    EmbeddingService,
    EmbeddingServiceNotConfigured,
    InvalidEmbeddingConfiguration,
    InvalidEmbeddingInput,
    get_embedding_service,
)
from text_chunking import TextChunk


class FakeEmbedding:
    """Minimal stand-in for ``types.ContentEmbedding``."""

    def __init__(self, values):
        self.values = values


class FakeResponse:
    """Minimal stand-in for ``types.EmbedContentResponse``."""

    def __init__(self, embeddings, *, truncated=False):
        self.embeddings = embeddings
        self.truncated = truncated


class FakeModels:
    """Record embedding calls and return deterministic fake vectors."""

    def __init__(self, *, dimension=3, response_factory=None):
        self.dimension = dimension
        self.response_factory = response_factory
        self.calls = []
        self.failures = []
        self.always_error = None

    async def embed_content(self, *, model, contents, config=None):
        self.calls.append(
            {"model": model, "contents": list(contents), "config": config}
        )

        failure = None
        if self.failures:
            failure = self.failures.pop(0)
        elif self.always_error is not None:
            failure = self.always_error
        if failure is not None:
            raise failure

        if self.response_factory is not None:
            return self.response_factory(contents)

        return FakeResponse(
            [FakeEmbedding(vector_for(text, self.dimension)) for text in contents]
        )


class FakeAio:
    def __init__(self, models):
        self.models = models


class FakeClient:
    """Minimal genai.Client replacement exposing ``aio.models``."""

    def __init__(self, models):
        self.aio = FakeAio(models)


def vector_for(text: str, dimension: int = 3) -> tuple[float, ...]:
    """A deterministic vector derived from the text, for order assertions."""
    base = (
        float(len(text)),
        float(sum(ord(char) for char in text) % 997),
        float(text.count(" ") + 1),
        float(len(set(text))),
    )
    return tuple(base[index % len(base)] for index in range(dimension))


def make_chunks(texts, document_id="doc-123"):
    return [
        TextChunk(document_id=document_id, chunk_index=index, text=text)
        for index, text in enumerate(texts)
    ]


def unique_texts(count):
    return [f"unique chunk body number {index} for embeddings" for index in range(count)]


def provider_error(cls, code, message="provider internal detail"):
    return cls(
        code,
        {"error": {"code": code, "message": message, "status": "ERROR"}},
    )


def make_sleep():
    delays = []

    async def sleep(delay):
        delays.append(delay)

    return sleep, delays


def make_service(models, **kwargs):
    return EmbeddingService(
        api_key="test-only-key",
        model="test-embedding-model",
        client=FakeClient(models),
        **kwargs,
    )


@pytest.fixture(autouse=True)
def reset_embedding_service_cache():
    get_embedding_service.cache_clear()
    yield
    get_embedding_service.cache_clear()


def test_200_uncached_chunks_make_exactly_four_api_calls():
    models = FakeModels()
    service = make_service(models)
    chunks = make_chunks(unique_texts(200))

    results = asyncio.run(service.embed_chunks(chunks))

    assert len(models.calls) == 4
    assert [len(call["contents"]) for call in models.calls] == [64, 64, 64, 8]
    assert all(call["model"] == "test-embedding-model" for call in models.calls)
    assert len(results) == 200


def test_repeated_identical_input_makes_zero_additional_calls():
    models = FakeModels()
    service = make_service(models)
    chunks = make_chunks(unique_texts(200))

    first = asyncio.run(service.embed_chunks(chunks))
    second = asyncio.run(service.embed_chunks(chunks))

    assert len(models.calls) == 4
    assert first == second
    assert service.cache_size == 200


def test_duplicate_chunk_text_reuses_one_cache_entry():
    models = FakeModels()
    service = make_service(models)
    chunks = make_chunks(["alpha", "beta", "alpha", "beta", "alpha"])

    results = asyncio.run(service.embed_chunks(chunks))

    assert len(models.calls) == 1
    assert models.calls[0]["contents"] == ["alpha", "beta"]
    assert service.cache_size == 2
    assert [result.embedding for result in results] == [
        vector_for("alpha"),
        vector_for("beta"),
        vector_for("alpha"),
        vector_for("beta"),
        vector_for("alpha"),
    ]


def test_exact_text_is_the_cache_key():
    models = FakeModels()
    service = make_service(models)

    asyncio.run(service.embed_chunks(make_chunks(["alpha", "alpha ", "alpha"])))

    assert len(models.calls) == 1
    assert models.calls[0]["contents"] == ["alpha", "alpha "]
    assert service.cache_size == 2


def test_rate_limit_is_retried_then_succeeds():
    models = FakeModels()
    models.failures = [provider_error(errors.ClientError, 429)]
    sleep, delays = make_sleep()
    service = make_service(models, sleep=sleep)

    results = asyncio.run(service.embed_chunks(make_chunks(["retry me"])))

    assert len(models.calls) == 2
    assert delays == [0.5]
    assert results[0].embedding == vector_for("retry me")


def test_transient_server_error_is_retried_then_succeeds():
    models = FakeModels()
    models.failures = [provider_error(errors.ServerError, 503)]
    sleep, delays = make_sleep()
    service = make_service(models, sleep=sleep)

    results = asyncio.run(service.embed_chunks(make_chunks(["server retry"])))

    assert len(models.calls) == 2
    assert delays == [0.5]
    assert results[0].embedding == vector_for("server retry")


def test_retry_exhaustion_raises_safe_error_with_bounded_backoff():
    models = FakeModels()
    models.always_error = provider_error(
        errors.ClientError, 429, message="secret provider detail"
    )
    sleep, delays = make_sleep()
    service = make_service(models, sleep=sleep, max_attempts=3)

    with pytest.raises(EmbeddingProviderError) as exc_info:
        asyncio.run(service.embed_chunks(make_chunks(["never succeeds"])))

    assert len(models.calls) == 3
    assert delays == [0.5, 1.0]
    assert "secret provider detail" not in str(exc_info.value)


def test_permanent_client_error_is_not_retried():
    models = FakeModels()
    models.always_error = provider_error(errors.ClientError, 400)
    sleep, delays = make_sleep()
    service = make_service(models, sleep=sleep, max_attempts=4)

    with pytest.raises(EmbeddingProviderError):
        asyncio.run(service.embed_chunks(make_chunks(["bad request"])))

    assert len(models.calls) == 1
    assert delays == []


def test_authentication_error_is_not_retried_and_is_mapped_safely():
    models = FakeModels()
    models.always_error = provider_error(errors.ClientError, 403)
    sleep, delays = make_sleep()
    service = make_service(models, sleep=sleep)

    with pytest.raises(EmbeddingAuthenticationError):
        asyncio.run(service.embed_chunks(make_chunks(["forbidden"])))

    assert len(models.calls) == 1
    assert delays == []


def test_partial_final_batch_is_handled():
    models = FakeModels()
    service = make_service(models)
    chunks = make_chunks(unique_texts(130))

    results = asyncio.run(service.embed_chunks(chunks))

    assert len(models.calls) == 3
    assert [len(call["contents"]) for call in models.calls] == [64, 64, 2]
    assert len(results) == 130


def test_results_preserve_order_document_ids_and_dimensions():
    models = FakeModels(dimension=5)
    service = make_service(models)
    texts = ["first", "second", "third", "first", "fourth"]
    chunks = make_chunks(texts, document_id="report-42")

    results = asyncio.run(service.embed_chunks(chunks))

    assert results == [
        ChunkEmbedding("report-42", index, vector_for(text, 5))
        for index, text in enumerate(texts)
    ]
    assert all(len(result.embedding) == 5 for result in results)


def test_empty_input_returns_empty_and_makes_no_calls():
    models = FakeModels()
    service = make_service(models)

    assert asyncio.run(service.embed_chunks([])) == []
    assert models.calls == []


def test_embed_query_uses_query_task_type_and_returns_one_vector():
    models = FakeModels()
    service = make_service(models)

    vector = asyncio.run(service.embed_query("when is launch?"))

    assert len(models.calls) == 1
    assert models.calls[0]["contents"] == ["when is launch?"]
    assert models.calls[0]["config"].task_type == "RETRIEVAL_QUERY"
    assert vector == vector_for("when is launch?")
    # Query vectors are deliberately not mixed into the chunk cache.
    assert service.cache_size == 0


@pytest.mark.parametrize("question", ["", "   ", "\n\t "])
def test_embed_query_rejects_blank_questions(question):
    models = FakeModels()
    service = make_service(models)

    with pytest.raises(InvalidEmbeddingInput):
        asyncio.run(service.embed_query(question))

    assert models.calls == []


def test_chunks_from_multiple_documents_keep_their_associations():
    models = FakeModels()
    service = make_service(models)
    first = make_chunks(["alpha", "beta"], document_id="doc-a")
    second = make_chunks(["gamma"], document_id="doc-b")

    results = asyncio.run(service.embed_chunks([*first, *second]))

    assert [(r.document_id, r.chunk_index) for r in results] == [
        ("doc-a", 0),
        ("doc-a", 1),
        ("doc-b", 0),
    ]
    assert [r.embedding for r in results] == [
        vector_for("alpha"),
        vector_for("beta"),
        vector_for("gamma"),
    ]


def test_invalid_provider_response_is_rejected():
    def wrong_count(contents):
        return FakeResponse([FakeEmbedding(vector_for(contents[0]))])

    models = FakeModels(response_factory=wrong_count)
    service = make_service(models)

    with pytest.raises(EmbeddingResponseError):
        asyncio.run(service.embed_chunks(make_chunks(["one", "two"])))


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse([FakeEmbedding([])]),
        FakeResponse([FakeEmbedding(["not-a-number"])]),
        FakeResponse([FakeEmbedding([1.0, 2.0]), FakeEmbedding([1.0])]),
        FakeResponse([FakeEmbedding([1.0, float("nan")])]),
        FakeResponse([FakeEmbedding([1.0, 2.0])], truncated=True),
        FakeResponse(None),
        None,
    ],
)
def test_malformed_provider_response_is_rejected(response):
    models = FakeModels(response_factory=lambda contents: response)
    service = make_service(models)

    with pytest.raises(EmbeddingResponseError):
        asyncio.run(service.embed_chunks(make_chunks(["text"])))


def test_missing_api_key_fails_before_any_call():
    models = FakeModels()
    service = EmbeddingService(
        api_key="",
        model="test-embedding-model",
        client=FakeClient(models),
    )

    with pytest.raises(EmbeddingServiceNotConfigured):
        asyncio.run(service.embed_chunks(make_chunks(["text"])))

    assert models.calls == []
    assert not service.is_configured


@pytest.mark.parametrize(
    ("chunks", "message"),
    [
        ([TextChunk("doc", 0, "   ")], "non-blank"),
        ([TextChunk("doc", 0, "")], "non-blank"),
        ([TextChunk("", 0, "text")], "document_id"),
        ([TextChunk("doc", -1, "text")], "chunk_index"),
        ([object()], "TextChunk"),
    ],
)
def test_invalid_chunks_are_rejected(chunks, message):
    service = make_service(FakeModels())

    with pytest.raises(InvalidEmbeddingInput, match=message):
        asyncio.run(service.embed_chunks(chunks))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"batch_size": 0}, "batch_size"),
        ({"batch_size": 65}, "batch_size"),
        ({"max_attempts": 0}, "max_attempts"),
        ({"retry_base_delay": -1.0}, "non-negative"),
        ({"retry_base_delay": 2.0, "retry_max_delay": 1.0}, "retry_max_delay"),
        ({"timeout": 0}, "timeout"),
    ],
)
def test_invalid_service_configuration_is_rejected(kwargs, message):
    with pytest.raises(InvalidEmbeddingConfiguration, match=message):
        EmbeddingService(
            api_key="test-only-key",
            model="test-embedding-model",
            client=FakeClient(FakeModels()),
            **kwargs,
        )


def test_default_batch_size_is_at_most_64():
    assert 1 <= DEFAULT_BATCH_SIZE <= 64


def test_client_reuses_the_existing_gemini_key_and_disables_sdk_retries(monkeypatch):
    captured = {}

    class RecordingClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.http_options = kwargs["http_options"]

    monkeypatch.setattr(embedding_service, "Client", RecordingClient)
    service = EmbeddingService(
        api_key="test-only-key",
        model="test-embedding-model",
        timeout=12.5,
    )

    client = service._get_client()

    assert client is service._get_client()
    assert captured["api_key"] == "test-only-key"
    assert client.http_options.timeout == 12500
    assert client.http_options.retry_options.attempts == 1


def test_get_embedding_service_reads_the_embedding_model_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", "custom-embedding-model")

    service = get_embedding_service()

    assert service.model == "custom-embedding-model"


def test_get_embedding_service_reuses_existing_gemini_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")
    monkeypatch.delenv("GEMINI_EMBEDDING_MODEL", raising=False)

    service = get_embedding_service()

    assert service.is_configured
    assert service.model == embedding_service.DEFAULT_EMBEDDING_MODEL
    assert get_embedding_service() is service
