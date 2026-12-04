"""Focused tests for structured AI output.

The provider is always faked. No test needs a Gemini key or a network call.
Each case checks that the service either returns a validated :class:`AIAnswer`
or raises one safe domain error, never raw provider text or a validation
traceback.
"""

import asyncio
import json
import logging

import httpx2
import pytest
from google.genai import _interactions_errors as interaction_errors

from ai_service import (
    AI_RESPONSE_FORMAT,
    AIAnswer,
    AIService,
    AIProviderResponseError,
    AIProviderUnavailable,
    AIStructuredOutputError,
)
from observability import APP_LOGGER_NAME

REQUEST = httpx2.Request(
    "POST",
    "https://generativelanguage.googleapis.com/v1beta/interactions",
)


class FakeInteraction:
    """Minimal stand-in for a Gemini Interaction object."""

    def __init__(self, output_text):
        self.output_text = output_text


class FakeInteractions:
    """Record calls and return a configured interaction or raise an error."""

    def __init__(self, *, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeAio:
    def __init__(self, interactions):
        self.interactions = interactions


class FakeClient:
    def __init__(self, interactions):
        self.aio = FakeAio(interactions)


def service_for(output_text: str | None = None, error=None) -> tuple[AIService, FakeInteractions]:
    interactions = FakeInteractions(
        response=None if output_text is None else FakeInteraction(output_text),
        error=error,
    )
    service = AIService(
        api_key="test-only-key",
        model="test-model",
        client=FakeClient(interactions),
    )
    return service, interactions


def payload(**overrides) -> dict:
    data = {
        "answer": "## Checklist\n\n- Freeze scope\n- Verify\n",
        "source_refs": [],
        "uncertainty": "",
    }
    data.update(overrides)
    return data


@pytest.fixture(autouse=True)
def capture_application_logs(caplog):
    caplog.set_level(logging.INFO, logger=APP_LOGGER_NAME)
    return caplog


def test_valid_structured_response_is_parsed_and_validated():
    service, interactions = service_for(
        json.dumps(
            payload(
                answer="## Release\n\n1. Freeze scope.\n2. Ship.\n",
                source_refs=["Release runbook"],
                uncertainty="Assumes the release window is unchanged.",
            )
        )
    )

    answer = asyncio.run(service.ask("How should I plan the release?"))

    assert isinstance(answer, AIAnswer)
    assert answer.answer == "## Release\n\n1. Freeze scope.\n2. Ship."
    assert answer.source_refs == ["Release runbook"]
    assert answer.uncertainty == "Assumes the release window is unchanged."
    assert interactions.calls[0]["response_format"] == AI_RESPONSE_FORMAT


def test_empty_source_references_are_allowed():
    service, _ = service_for(json.dumps(payload(source_refs=[])))

    answer = asyncio.run(service.ask("What is a reasonable first step?"))

    assert answer.source_refs == []


def test_notes_and_references_are_trimmed():
    service, _ = service_for(
        json.dumps(
            payload(
                source_refs=["  Release runbook  ", "   "],
                uncertainty="  Assumes the release window.  ",
            )
        )
    )

    answer = asyncio.run(service.ask("question"))

    assert answer.source_refs == ["Release runbook"]
    assert answer.uncertainty == "Assumes the release window."


def test_malformed_json_is_rejected_safely(caplog):
    provider_text = "this is not JSON and must not be logged"
    service, _ = service_for(provider_text)

    with pytest.raises(AIStructuredOutputError) as exc_info:
        asyncio.run(service.ask("question"))

    assert isinstance(exc_info.value, AIProviderResponseError)
    assert exc_info.value.status_code == 502
    assert exc_info.value.public_detail == "AI service returned an invalid response"
    assert "outcome=invalid_output" in caplog.text
    assert provider_text not in caplog.text


def test_missing_required_field_is_rejected():
    incomplete = payload()
    del incomplete["uncertainty"]
    service, _ = service_for(json.dumps(incomplete))

    with pytest.raises(AIStructuredOutputError):
        asyncio.run(service.ask("question"))


@pytest.mark.parametrize(
    "broken",
    [
        payload(answer=123),
        payload(answer=None),
        payload(source_refs="not-a-list"),
        payload(source_refs=[1, 2, 3]),
        payload(uncertainty=[]),
    ],
    ids=[
        "answer-number",
        "answer-null",
        "refs-string",
        "refs-numbers",
        "uncertainty-list",
    ],
)
def test_invalid_field_types_are_rejected(broken):
    service, _ = service_for(json.dumps(broken))

    with pytest.raises(AIStructuredOutputError):
        asyncio.run(service.ask("question"))


def test_non_object_json_is_rejected():
    service, _ = service_for(json.dumps(["answer", "refs"]))

    with pytest.raises(AIStructuredOutputError):
        asyncio.run(service.ask("question"))


def test_blank_answer_is_rejected():
    service, _ = service_for(json.dumps(payload(answer="   ")))

    with pytest.raises(AIStructuredOutputError):
        asyncio.run(service.ask("question"))


def test_provider_failure_is_mapped_safely(caplog):
    provider_message = "provider internal detail"
    error = interaction_errors.InternalServerError(
        provider_message,
        response=httpx2.Response(500, request=REQUEST),
        body=None,
    )
    service, _ = service_for(error=error)

    with pytest.raises(AIProviderUnavailable) as exc_info:
        asyncio.run(service.ask("question"))

    assert exc_info.value.status_code == 502
    assert exc_info.value.public_detail == "AI service unavailable"
    assert provider_message not in caplog.text


def test_structured_schema_is_derived_from_the_pydantic_model():
    schema = AI_RESPONSE_FORMAT["schema"]

    assert AI_RESPONSE_FORMAT["type"] == "text"
    assert AI_RESPONSE_FORMAT["mime_type"] == "application/json"
    assert schema["type"] == "object"
    assert set(schema["required"]) == {"answer", "source_refs", "uncertainty"}
    assert schema["properties"]["answer"]["type"] == "string"
    assert schema["properties"]["uncertainty"]["type"] == "string"
    assert schema["properties"]["source_refs"]["type"] == "array"
    assert schema["properties"]["source_refs"]["items"] == {"type": "string"}
    # Purely cosmetic OpenAPI keys are stripped from the provider-facing schema.
    assert "title" not in schema
    assert "example" not in schema
