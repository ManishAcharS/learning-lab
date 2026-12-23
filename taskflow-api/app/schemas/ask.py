"""Request and response schemas for the grounded ``POST /ask`` endpoint."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.ai.sanitize import sanitize_question

MAX_QUESTION_LENGTH = 2000


class AskRequest(BaseModel):
    """One untrusted question; identity is never accepted from the body."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "When is the TaskFlow launch?",
                "conversation_id": 12,
            }
        }
    )

    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        description=(
            "Grounded question, 1-2000 characters after control-character "
            "sanitization and whitespace trimming. It is screened by the "
            "input guardrails and answered only from the authenticated user's "
            "retrieved document chunks."
        ),
        examples=["When is the TaskFlow launch?"],
    )
    conversation_id: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional existing conversation owned by the authenticated user. "
            "Omit to start a new conversation. A missing or other user's ID "
            "returns 404."
        ),
        examples=[12],
    )

    @field_validator("question", mode="before")
    @classmethod
    def validate_question(cls, value: object) -> object:
        """Sanitize text before Pydantic checks the 1-2000 length bounds.

        Non-string values pass through so Pydantic reports its standard type
        error. Sanitization never truncates, so oversized input cannot bypass
        the maximum length check that runs afterwards.
        """
        if isinstance(value, str):
            return sanitize_question(value)
        return value


class AskSource(BaseModel):
    """One retrieved chunk cited by the grounded answer."""

    document_id: str = Field(
        min_length=1,
        max_length=64,
        description="Source document ID that passed the ownership filter.",
        examples=["4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c"],
    )
    chunk_index: int = Field(
        ge=0,
        description="Zero-based position of the chunk in its source document.",
        examples=[0],
    )
    snippet: str = Field(
        min_length=1,
        description="The retrieved chunk text used as context for the answer.",
        examples=["The TaskFlow launch is on December 20."],
    )


class AskResponse(BaseModel):
    """A grounded answer with only validated, deduplicated retrieved sources."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "conversation_id": 12,
                "answer": "The TaskFlow launch is on December 20. [1]",
                "sources": [
                    {
                        "document_id": "4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c",
                        "chunk_index": 0,
                        "snippet": "The TaskFlow launch is on December 20.",
                    }
                ],
                "prompt_version": "answer_v2",
                "latency_ms": 123,
            }
        }
    )

    conversation_id: int = Field(
        ge=1,
        description=(
            "Persistent conversation that owns this question-answer turn. "
            "Pass it on the next request to continue the conversation."
        ),
        examples=[12],
    )
    answer: str = Field(
        description=(
            "Grounded answer, or exactly 'I don't know based on the documents' "
            "when the model refuses or no valid supporting source is cited."
        ),
        examples=["The TaskFlow launch is on December 20. [1]"],
    )
    sources: list[AskSource] = Field(
        default_factory=list,
        description=(
            "Retrieved chunks actually cited by the validated answer, in "
            "citation order and deduplicated. Empty on refusal."
        ),
    )
    prompt_version: str = Field(
        description="Versioned grounded-answer prompt identifier.",
        examples=["answer_v2"],
    )
    latency_ms: int = Field(
        ge=0,
        description="End-to-end request processing time in milliseconds.",
        examples=[123],
    )
