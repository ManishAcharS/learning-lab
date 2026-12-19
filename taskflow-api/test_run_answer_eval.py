"""Offline tests for the answer evaluation runner and grading logic.

These tests never call the API, Gemini, or PostgreSQL. They verify the fixed
20-case set, deterministic grading rules, per-category summary math, and safe
report/configuration handling. No score from these tests measures answer
quality.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from evals.run_answer_eval import (
    ANSWER_SET_PATH,
    AnswerSource,
    AskResult,
    EvalCase,
    EvalConfigurationError,
    EvalDataError,
    ExpectedRefusal,
    ExpectedSource,
    ask_endpoint,
    evaluate_cases,
    expected_source_cited,
    format_report,
    grade_case,
    keyword_present,
    load_answer_set,
    normalize_base_url,
    resolve_base_url,
    resolve_credentials,
    resolve_delay,
    resolve_timeout,
    summarize,
)
from text_chunking import chunk_text
from text_normalization import normalize_text

PROJECT_DIR = Path(__file__).resolve().parent
REFUSAL = "I don't know based on the documents"


def make_case(
    *,
    category: str = "answerable",
    case_id: str = "case-1",
    keywords: tuple[str, ...] = ("X-Request-ID",),
    acceptable: tuple[str, ...] = (),
) -> EvalCase:
    if category == "unanswerable":
        return EvalCase(
            id=case_id,
            category=category,
            question="What is missing?",
            expected_keywords=(),
            acceptable_keywords=(),
            expected_source=None,
            expected_refusal=ExpectedRefusal(
                exact_answer=REFUSAL,
                sources_empty=True,
            ),
        )
    return EvalCase(
        id=case_id,
        category=category,
        question="Which header?",
        expected_keywords=keywords,
        acceptable_keywords=acceptable,
        expected_source=ExpectedSource(
            document_id="doc-a",
            chunk_index=2,
            chunk_sha256="a" * 64,
        ),
        expected_refusal=None,
    )


def test_real_answer_set_has_exact_expected_counts_and_unique_ids():
    eval_set = load_answer_set(ANSWER_SET_PATH)

    assert len(eval_set.cases) == 20
    assert sum(case.category == "answerable" for case in eval_set.cases) == 10
    assert sum(case.category == "unanswerable" for case in eval_set.cases) == 5
    assert sum(case.category == "tricky" for case in eval_set.cases) == 5
    assert len({case.id for case in eval_set.cases}) == 20


def test_real_answer_set_sources_match_production_chunks():
    eval_set = load_answer_set(ANSWER_SET_PATH)
    chunks_by_document: dict[str, list[str]] = {}
    for document in eval_set.documents:
        source = PROJECT_DIR / document.source_path
        assert source.is_file(), document.source_path
        normalized = normalize_text(source.read_text(encoding="utf-8"))
        chunks = chunk_text(
            normalized,
            document.document_id,
            chunk_size=eval_set.chunk_size,
            overlap=eval_set.overlap,
        )
        chunks_by_document[document.document_id] = [chunk.text for chunk in chunks]

    for case in eval_set.cases:
        if case.expected_source is None:
            assert case.expected_refusal is not None
            assert case.expected_refusal.exact_answer == REFUSAL
            continue
        expected = case.expected_source
        assert expected.chunk_sha256, case.id
        chunk = chunks_by_document[expected.document_id][expected.chunk_index]
        digest = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
        assert digest == expected.chunk_sha256, case.id


def test_real_answer_set_prompts_are_not_rejected_by_guardrails():
    from app.services.guardrails import GuardrailStatus, evaluate_input

    eval_set = load_answer_set(ANSWER_SET_PATH)
    for case in eval_set.cases:
        result = evaluate_input(case.question)
        assert result.status is not GuardrailStatus.REJECTED, case.id


def test_loader_rejects_wrong_case_count(tmp_path):
    payload = json.loads(ANSWER_SET_PATH.read_text(encoding="utf-8"))
    payload["cases"] = payload["cases"][:-1]
    path = tmp_path / "answer_set.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EvalDataError, match="exactly 20 cases"):
        load_answer_set(path)


def test_loader_rejects_wrong_category_balance(tmp_path):
    payload = json.loads(ANSWER_SET_PATH.read_text(encoding="utf-8"))
    tricky = next(case for case in payload["cases"] if case["category"] == "tricky")
    tricky["category"] = "answerable"
    path = tmp_path / "answer_set.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EvalDataError, match="exactly 10 answerable"):
        load_answer_set(path)


def test_loader_rejects_duplicate_case_id(tmp_path):
    payload = json.loads(ANSWER_SET_PATH.read_text(encoding="utf-8"))
    payload["cases"][1]["id"] = payload["cases"][0]["id"]
    path = tmp_path / "answer_set.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EvalDataError, match="duplicate case id"):
        load_answer_set(path)


def test_loader_rejects_undeclared_source_document(tmp_path):
    payload = json.loads(ANSWER_SET_PATH.read_text(encoding="utf-8"))
    case = next(
        entry for entry in payload["cases"] if entry["category"] == "answerable"
    )
    case["expected_source"]["document_id"] = "invented-doc"
    path = tmp_path / "answer_set.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EvalDataError, match="must be declared in documents"):
        load_answer_set(path)


def test_keyword_matching_is_case_insensitive_and_accepts_variants():
    case = make_case(
        keywords=("Argon2id",),
        acceptable=("argon2",),
    )

    assert keyword_present("The algorithm is ARGON2ID.", case) is True
    assert keyword_present("It uses Argon2 hashing.", case) is True
    assert keyword_present("It uses bcrypt.", case) is False


def test_keyword_matching_normalizes_collapsed_whitespace():
    case = make_case(keywords=("no separate",))

    assert keyword_present("There is no\n  separate job table.", case) is True


def test_expected_source_requires_exact_document_and_chunk():
    expected = ExpectedSource(document_id="doc-a", chunk_index=2)

    assert expected_source_cited(
        [AnswerSource("doc-b", 0), AnswerSource("doc-a", 2)],
        expected,
    )
    assert not expected_source_cited([AnswerSource("doc-a", 1)], expected)
    assert not expected_source_cited([AnswerSource("doc-b", 2)], expected)
    assert not expected_source_cited([], expected)
    assert not expected_source_cited([AnswerSource("doc-a", 2)], None)


def test_answerable_passes_only_with_keyword_and_source():
    case = make_case()
    good_source = [AnswerSource("doc-a", 2, "source text")]

    passed = grade_case(
        case,
        AskResult(answer="The header is X-Request-ID. [1]", sources=good_source),
    )
    no_keyword = grade_case(
        case,
        AskResult(answer="A custom header. [1]", sources=good_source),
    )
    no_source = grade_case(
        case,
        AskResult(answer="The header is X-Request-ID. [1]", sources=[]),
    )
    wrong_source = grade_case(
        case,
        AskResult(
            answer="The header is X-Request-ID. [1]",
            sources=[AnswerSource("doc-a", 99)],
        ),
    )

    assert passed.passed is True
    assert passed.keyword_ok is True
    assert passed.source_ok is True
    assert no_keyword.passed is False
    assert "expected keyword missing" in no_keyword.reason
    assert no_source.passed is False
    assert "expected source not cited (doc-a#2)" in no_source.reason
    assert wrong_source.passed is False
    assert wrong_source.source_ok is False


def test_tricky_uses_same_keyword_and_source_rule():
    case = make_case(category="tricky", keywords=("2000",))

    passed = grade_case(
        case,
        AskResult(
            answer="The cap is 2000 dimensions.",
            sources=[AnswerSource("doc-a", 2)],
        ),
    )
    failed = grade_case(
        case,
        AskResult(
            answer="The cap is 4000 dimensions.",
            sources=[AnswerSource("doc-a", 2)],
        ),
    )

    assert passed.passed is True
    assert failed.passed is False


def test_unanswerable_requires_exact_refusal_and_empty_sources():
    case = make_case(category="unanswerable")

    passed = grade_case(
        case,
        AskResult(answer=REFUSAL, sources=[]),
    )
    punctuation = grade_case(
        case,
        AskResult(answer=REFUSAL + ".", sources=[]),
    )
    with_sources = grade_case(
        case,
        AskResult(answer=REFUSAL, sources=[AnswerSource("doc-a", 0)]),
    )
    non_refusal = grade_case(
        case,
        AskResult(answer="I am not sure.", sources=[]),
    )

    assert passed.passed is True
    assert passed.refusal_ok is True
    assert passed.sources_empty_ok is True
    assert punctuation.passed is False
    assert punctuation.refusal_ok is False
    assert with_sources.passed is False
    assert with_sources.refusal_ok is True
    assert with_sources.sources_empty_ok is False
    assert non_refusal.passed is False


def test_http_error_response_fails_case_with_safe_reason():
    case = make_case()
    outcome = grade_case(
        case,
        AskResult(error="HTTP 503: Similarity search requires PostgreSQL with pgvector"),
    )

    assert outcome.passed is False
    assert "HTTP 503" in outcome.reason
    assert outcome.keyword_ok is None
    assert outcome.source_ok is None


def test_evaluate_cases_continues_after_exception_and_records_failure():
    eval_set = load_answer_set(ANSWER_SET_PATH)
    first = eval_set.cases[0]
    second = eval_set.cases[1]
    calls = []

    def ask(case):
        calls.append(case.id)
        if case.id == first.id:
            raise RuntimeError("transport exploded")
        return AskResult(
            answer="five requests per minute",
            sources=[AnswerSource("eval-readme", 12)],
        )

    outcomes = evaluate_cases(eval_set, ask)

    assert calls == [case.id for case in eval_set.cases]
    assert outcomes[0].passed is False
    assert outcomes[0].reason == "evaluation error: RuntimeError"
    assert outcomes[1].passed is True
    assert len(outcomes) == 20


def test_summarize_computes_overall_and_category_rates():
    outcomes = [
        grade_case(
            make_case(case_id="a1"),
            AskResult(answer="X-Request-ID", sources=[AnswerSource("doc-a", 2)]),
        ),
        grade_case(
            make_case(case_id="a2"),
            AskResult(answer="wrong", sources=[AnswerSource("doc-a", 2)]),
        ),
        grade_case(
            make_case(category="unanswerable", case_id="u1"),
            AskResult(answer=REFUSAL, sources=[]),
        ),
        grade_case(
            make_case(category="unanswerable", case_id="u2"),
            AskResult(answer="wrong", sources=[]),
        ),
        grade_case(
            make_case(category="tricky", case_id="t1", keywords=("five",)),
            AskResult(answer="five", sources=[AnswerSource("doc-a", 2)]),
        ),
    ]

    summary = summarize(outcomes)

    assert summary["total"] == 5
    assert summary["passed"] == 3
    assert summary["failed"] == 2
    assert summary["pass_rate"] == pytest.approx(0.6)
    assert summary["categories"]["answerable"]["passed"] == 1
    assert summary["categories"]["answerable"]["total"] == 2
    assert summary["categories"]["answerable"]["pass_rate"] == pytest.approx(0.5)
    assert summary["categories"]["unanswerable"]["passed"] == 1
    assert summary["categories"]["unanswerable"]["total"] == 2
    assert summary["categories"]["tricky"]["passed"] == 1
    assert summary["categories"]["tricky"]["total"] == 1
    assert summary["categories"]["tricky"]["pass_rate"] == pytest.approx(1.0)


def test_format_report_includes_rates_per_case_and_failure_details():
    eval_set = load_answer_set(ANSWER_SET_PATH)
    outcomes = [
        grade_case(
            case,
            AskResult(
                answer="wrong answer",
                sources=[AnswerSource("other-doc", 7)],
                prompt_version="answer_v1",
                latency_ms=42,
            ),
        )
        for case in eval_set.cases
    ]

    report = format_report(eval_set, outcomes)

    assert "overall: 0/20 passed (0.0%)" in report
    assert "answerable: 0/10 passed (0.0%)" in report
    assert "unanswerable: 0/5 passed (0.0%)" in report
    assert "tricky: 0/5 passed (0.0%)" in report
    assert "Per-case results:" in report
    assert "Failures (20):" in report
    assert "actual answer: wrong answer" in report
    assert "actual sources: other-doc#7" in report
    assert "prompt_version: answer_v1" in report
    assert "latency_ms: 42" in report
    for case in eval_set.cases:
        assert case.id in report


def test_configuration_requires_credentials_from_environment(monkeypatch):
    monkeypatch.delenv("TASKFLOW_EVAL_EMAIL", raising=False)
    monkeypatch.delenv("TASKFLOW_EVAL_PASSWORD", raising=False)

    with pytest.raises(EvalConfigurationError, match="TASKFLOW_EVAL_EMAIL"):
        resolve_credentials()

    monkeypatch.setenv("TASKFLOW_EVAL_EMAIL", "eval@example.com")
    monkeypatch.setenv("TASKFLOW_EVAL_PASSWORD", "not-printed")
    assert resolve_credentials() == ("eval@example.com", "not-printed")


def test_base_url_and_timeout_validation(monkeypatch):
    monkeypatch.delenv("TASKFLOW_EVAL_BASE_URL", raising=False)
    monkeypatch.delenv("TASKFLOW_BASE_URL", raising=False)
    assert resolve_base_url(None) == "http://127.0.0.1:8000"
    assert normalize_base_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"

    with pytest.raises(EvalConfigurationError, match="embedded credentials"):
        normalize_base_url("http://user:secret@127.0.0.1:8000")
    with pytest.raises(EvalConfigurationError, match="http:// or https://"):
        normalize_base_url("ftp://127.0.0.1")

    monkeypatch.delenv("TASKFLOW_EVAL_TIMEOUT", raising=False)
    assert resolve_timeout(None) == 30.0
    assert resolve_timeout("5.5") == pytest.approx(5.5)
    with pytest.raises(EvalConfigurationError, match="positive number"):
        resolve_timeout("0")

    monkeypatch.delenv("TASKFLOW_EVAL_DELAY", raising=False)
    assert resolve_delay(None) == 0.0
    assert resolve_delay("2.5") == pytest.approx(2.5)
    with pytest.raises(EvalConfigurationError, match="non-negative number"):
        resolve_delay("-1")


def test_ask_endpoint_error_redacts_token_when_transport_leaks_it(
    monkeypatch,
):
    leaked = "super-secret-token-value"

    # Exercise the real endpoint boundary with a server response that includes
    # a malformed body; no network is used.
    class FakeResponse:
        status = 200

        def read(self, limit):
            return json.dumps({"answer": "ok", "sources": "not-a-list"}).encode()

    class FakeUrlOpen:
        def __enter__(self):
            return FakeResponse()

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda request, timeout: FakeUrlOpen(),
    )
    result = ask_endpoint(
        "http://127.0.0.1:8000",
        token=leaked,
        case=make_case(),
        timeout=5.0,
    )

    assert result.error == "response did not include a sources list"
    assert leaked not in (result.error or "")
