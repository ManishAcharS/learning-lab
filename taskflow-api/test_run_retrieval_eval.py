"""Offline tests for the retrieval evaluation harness.

These tests never touch PostgreSQL, pgvector, or an embedding provider. They
exercise the ranking and recall math, duplicate/missing handling, empty sets,
malformed evaluation data, and per-question error capture with a mocked search.
No recall score from these tests is a real retrieval measurement.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from evals.run_retrieval_eval import (
    EvalDataError,
    EvalExample,
    EvalSet,
    QuestionOutcome,
    evaluate,
    first_relevant_rank,
    format_report,
    load_eval_set,
    ranked_keys,
    recall_at,
    recall_summary,
    resolve_database_url,
)
from evals.run_retrieval_eval import EvalConfigurationError


@dataclass(frozen=True)
class FakeResult:
    document_id: str
    chunk_index: int
    text: str = ""
    similarity: float = 0.0


def make_example(
    *,
    question_id: str = "q1",
    document_id: str = "doc-a",
    chunk_index: int = 2,
) -> EvalExample:
    return EvalExample(
        id=question_id,
        question="What is the answer?",
        expected_document_id=document_id,
        expected_chunk_index=chunk_index,
        expected_chunk_sha256="a" * 64,
    )


def make_set(questions: list[EvalExample]) -> EvalSet:
    return EvalSet(
        questions=tuple(questions),
        documents=(),
        chunk_size=1000,
        overlap=100,
    )


def write_eval_set(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "retrieval_set.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def minimal_payload() -> dict:
    return {
        "version": 1,
        "chunking": {"chunk_size": 1000, "overlap": 100},
        "documents": [
            {
                "document_id": "doc-a",
                "source_path": "README.md",
                "filename": "README.md",
            }
        ],
        "questions": [
            {
                "id": "q1",
                "question": "Where is the answer?",
                "expected_document_id": "doc-a",
                "expected_chunk_index": 2,
                "expected_chunk_sha256": "b" * 64,
            }
        ],
    }


def test_expected_chunk_at_rank_one_is_recalled_at_every_k():
    example = make_example()
    results = [FakeResult("doc-a", 2), FakeResult("doc-b", 0)]

    assert first_relevant_rank(results, example) == 1
    assert all(recall_at(results, example, k) for k in (1, 3, 5))


def test_expected_chunk_at_rank_three_only_counts_for_three_and_five():
    example = make_example()
    results = [
        FakeResult("doc-b", 0),
        FakeResult("doc-c", 1),
        FakeResult("doc-a", 2),
    ]

    assert first_relevant_rank(results, example) == 3
    assert recall_at(results, example, 1) is False
    assert recall_at(results, example, 3) is True
    assert recall_at(results, example, 5) is True


def test_missing_expected_chunk_has_no_rank_and_is_never_recalled():
    example = make_example()
    results = [FakeResult("doc-b", 0), FakeResult("doc-c", 1)]

    assert first_relevant_rank(results, example) is None
    assert first_relevant_rank([], example) is None
    assert recall_at(results, example, 5) is False


def test_duplicate_pages_do_not_change_the_first_relevant_rank():
    example = make_example()
    results = [
        FakeResult("doc-b", 0),
        FakeResult("doc-b", 0),
        FakeResult("doc-b", 0),
        FakeResult("doc-a", 2),
    ]

    assert ranked_keys(results) == [("doc-b", 0), ("doc-a", 2)]
    assert first_relevant_rank(results, example) == 2


def test_duplicate_expected_chunk_uses_its_first_occurrence():
    example = make_example()
    results = [
        FakeResult("doc-a", 2),
        FakeResult("doc-a", 2),
    ]

    assert first_relevant_rank(results, example) == 1


def test_recall_summary_averages_over_all_questions():
    hit_first = QuestionOutcome(
        example=make_example(question_id="q1"),
        results=[FakeResult("doc-a", 2)],
        rank=1,
    )
    hit_third = QuestionOutcome(
        example=make_example(question_id="q2"),
        results=[
            FakeResult("doc-b", 0),
            FakeResult("doc-c", 1),
            FakeResult("doc-a", 2),
        ],
        rank=3,
    )
    miss = QuestionOutcome(
        example=make_example(question_id="q3"),
        results=[FakeResult("doc-b", 0)],
        rank=None,
    )
    errored = QuestionOutcome(
        example=make_example(question_id="q4"),
        results=[FakeResult("doc-a", 2)],
        rank=None,
        error="RuntimeError: provider down",
    )

    summary = recall_summary([hit_first, hit_third, miss, errored])

    assert summary[1] == pytest.approx(0.25)
    assert summary[3] == pytest.approx(0.50)
    assert summary[5] == pytest.approx(0.50)


def test_recall_summary_of_empty_set_is_zero_not_an_error():
    assert recall_summary([]) == {1: 0.0, 3: 0.0, 5: 0.0}


def test_recall_at_rejects_non_positive_k():
    with pytest.raises(ValueError):
        recall_at([], make_example(), 0)


def test_evaluate_captures_retrieval_errors_per_question():
    examples = [
        make_example(question_id="q1"),
        make_example(question_id="q2"),
    ]
    eval_set = make_set(examples)

    async def search(example):
        if example.id == "q1":
            raise RuntimeError("database down")
        return [FakeResult("doc-a", 2)]

    outcomes = asyncio.run(evaluate(eval_set, search))

    assert outcomes[0].error is not None
    assert "database down" in outcomes[0].error
    assert outcomes[0].rank is None
    assert outcomes[1].error is None
    assert outcomes[1].rank == 1
    assert recall_summary(outcomes)[1] == pytest.approx(0.5)


def test_format_report_lists_every_failure_with_retrieved_chunks():
    failure = QuestionOutcome(
        example=make_example(question_id="q9"),
        results=[FakeResult("doc-x", 4, "some retrieved text", 0.42)],
        rank=None,
    )
    report = format_report(make_set([failure.example]), [failure])

    assert "Failures (1)" in report
    assert "q9" in report
    assert "doc-x chunk_index=4" in report
    assert "some retrieved text" in report


def test_load_eval_set_accepts_a_valid_file(tmp_path):
    loaded = load_eval_set(write_eval_set(tmp_path, minimal_payload()))

    assert len(loaded.questions) == 1
    assert loaded.questions[0].expected_chunk_index == 2
    assert loaded.documents[0].document_id == "doc-a"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload.update(version=99),
        lambda payload: payload.update(chunking={}),
        lambda payload: payload.update(documents=[]),
        lambda payload: payload.update(questions=[]),
        lambda payload: payload["questions"][0].pop("expected_chunk_sha256"),
        lambda payload: payload["questions"][0].update(expected_chunk_index=-1),
        lambda payload: payload["questions"][0].update(expected_chunk_index=True),
        lambda payload: payload["questions"][0].update(expected_chunk_sha256="xyz"),
        lambda payload: payload["questions"][0].update(expected_document_id="missing"),
        lambda payload: payload["questions"].append(dict(payload["questions"][0])),
        lambda payload: payload["documents"].append(dict(payload["documents"][0])),
    ],
)
def test_load_eval_set_rejects_malformed_data(tmp_path, mutate):
    payload = minimal_payload()
    mutate(payload)

    with pytest.raises(EvalDataError):
        load_eval_set(write_eval_set(tmp_path, payload))


def test_load_eval_set_rejects_invalid_json(tmp_path):
    path = tmp_path / "retrieval_set.json"
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(EvalDataError):
        load_eval_set(path)


def test_load_eval_set_rejects_missing_file(tmp_path):
    with pytest.raises(EvalDataError):
        load_eval_set(tmp_path / "absent.json")


def test_resolve_database_url_rejects_sqlite(monkeypatch):
    for variable in (
        "TASKFLOW_EVAL_POSTGRES_URL",
        "TASKFLOW_TEST_POSTGRES_URL",
        "DATABASE_URL",
    ):
        monkeypatch.delenv(variable, raising=False)

    with pytest.raises(EvalConfigurationError):
        resolve_database_url("sqlite:///taskflow.db")


def test_resolve_database_url_prefers_explicit_postgres(monkeypatch):
    for variable in (
        "TASKFLOW_EVAL_POSTGRES_URL",
        "TASKFLOW_TEST_POSTGRES_URL",
        "DATABASE_URL",
    ):
        monkeypatch.delenv(variable, raising=False)

    assert resolve_database_url("postgresql://user:pass@localhost/eval").startswith(
        "postgresql+psycopg://"
    )
