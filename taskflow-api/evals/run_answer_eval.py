"""Answer-quality evaluation against a live local ``POST /ask`` endpoint.

This runner sends the fixed cases in ``evals/answer_set.json`` to an already
running TaskFlow API, authenticates through the real ``POST /auth/login`` form
flow, and grades each response deterministically:

* ``answerable`` and ``tricky`` cases pass only when the answer contains an
  expected/acceptable keyword AND the returned sources include the expected
  ``document_id`` and ``chunk_index``.
* ``unanswerable`` cases pass only when the answer is exactly the configured
  refusal text AND the returned sources list is empty.

No provider or retrieval logic is mocked or bypassed. Credentials and API keys
are never hardcoded: the email/password come from environment variables, and
this script never prints the password, access token, or request headers.

Configuration
-------------
``TASKFLOW_EVAL_BASE_URL`` (or ``TASKFLOW_BASE_URL``)
    API base URL, default ``http://127.0.0.1:8000``.
``TASKFLOW_EVAL_EMAIL``
    Registered account email for the account that owns the evaluation corpus.
``TASKFLOW_EVAL_PASSWORD``
    Password for that account.
``TASKFLOW_EVAL_TIMEOUT``
    Per-request HTTP timeout in seconds, default ``30``.
``TASKFLOW_EVAL_DELAY``
    Optional pause in seconds between cases, default ``0``. Useful for
    provider free-tier rate limits without changing the endpoint under test.

The evaluation corpus must already be owned by that account (for example via
``evals/run_retrieval_eval.py --seed``).

Usage
-----
    python evals/run_answer_eval.py

Exit codes: ``0`` every case passed, ``1`` at least one case failed, ``2``
missing configuration, invalid evaluation data, or login failure.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ANSWER_SET_PATH = REPO_ROOT / "evals" / "answer_set.json"

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_DELAY_SECONDS = 0.0
BASE_URL_ENV_VARS = ("TASKFLOW_EVAL_BASE_URL", "TASKFLOW_BASE_URL")
EMAIL_ENV_VAR = "TASKFLOW_EVAL_EMAIL"
PASSWORD_ENV_VAR = "TASKFLOW_EVAL_PASSWORD"
TIMEOUT_ENV_VAR = "TASKFLOW_EVAL_TIMEOUT"
DELAY_ENV_VAR = "TASKFLOW_EVAL_DELAY"

CATEGORIES = ("answerable", "unanswerable", "tricky")
EXPECTED_CATEGORY_COUNTS = {
    "answerable": 10,
    "unanswerable": 5,
    "tricky": 5,
}
EXPECTED_TOTAL_CASES = sum(EXPECTED_CATEGORY_COUNTS.values())
DEFAULT_REFUSAL = "I don't know based on the documents"


class EvalDataError(ValueError):
    """The evaluation set is missing, malformed, or internally inconsistent."""


class EvalConfigurationError(RuntimeError):
    """The environment or CLI configuration cannot run the evaluation."""


class ApiError(RuntimeError):
    """A safe, already-redacted failure from the API under test."""


@dataclass(frozen=True, slots=True)
class ExpectedSource:
    """The chunk that a grounded answer must cite."""

    document_id: str
    chunk_index: int
    chunk_sha256: str = ""


@dataclass(frozen=True, slots=True)
class ExpectedRefusal:
    """The exact refusal contract for an unanswerable question."""

    exact_answer: str
    sources_empty: bool


@dataclass(frozen=True, slots=True)
class EvalCase:
    """One fixed question and its deterministic grading contract."""

    id: str
    category: str
    question: str
    expected_keywords: tuple[str, ...]
    acceptable_keywords: tuple[str, ...]
    expected_source: ExpectedSource | None
    expected_refusal: ExpectedRefusal | None


@dataclass(frozen=True, slots=True)
class EvalDocument:
    """One source document referenced by the answer set."""

    document_id: str
    source_path: str
    filename: str


@dataclass(frozen=True, slots=True)
class EvalSet:
    """A validated answer evaluation set."""

    cases: tuple[EvalCase, ...]
    documents: tuple[EvalDocument, ...]
    refusal: str
    chunk_size: int
    overlap: int


@dataclass(frozen=True, slots=True)
class AnswerSource:
    """One source returned by ``POST /ask``."""

    document_id: str
    chunk_index: int
    snippet: str = ""


@dataclass(slots=True)
class AskResult:
    """One parsed ``POST /ask`` response or a safe transport error."""

    answer: str = ""
    sources: list[AnswerSource] = field(default_factory=list)
    prompt_version: str = ""
    latency_ms: int | None = None
    http_status: int | None = None
    error: str | None = None


@dataclass(slots=True)
class CaseOutcome:
    """The response, individual checks, and final grade for one case."""

    case: EvalCase
    response: AskResult
    passed: bool = False
    keyword_ok: bool | None = None
    source_ok: bool | None = None
    refusal_ok: bool | None = None
    sources_empty_ok: bool | None = None
    reason: str = ""


# ---------------------------------------------------------------------------
# Evaluation-set validation
# ---------------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvalDataError(message)


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _string_list(value: Any, field_name: str) -> tuple[str, ...]:
    _require(isinstance(value, list), f"{field_name} must be a list")
    items: list[str] = []
    for position, item in enumerate(value):
        _require(
            _non_empty_string(item),
            f"{field_name}[{position}] must be a non-empty string",
        )
        items.append(item.strip())
    return tuple(items)


def load_answer_set(path: Path = ANSWER_SET_PATH) -> EvalSet:
    """Load and strictly validate the 20-case answer evaluation set."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EvalDataError(f"answer set not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise EvalDataError(f"answer set is not valid JSON: {exc}") from exc

    _require(isinstance(raw, dict), "answer set must be a JSON object")
    _require(raw.get("version") == 1, "unsupported answer set version")

    refusal = raw.get("refusal")
    _require(_non_empty_string(refusal), "refusal must be a non-empty string")

    chunking = raw.get("chunking")
    _require(isinstance(chunking, dict), "chunking must be an object")
    chunk_size = chunking.get("chunk_size")
    overlap = chunking.get("overlap")
    _require(
        isinstance(chunk_size, int)
        and not isinstance(chunk_size, bool)
        and chunk_size > 0,
        "chunking.chunk_size must be a positive integer",
    )
    _require(
        isinstance(overlap, int)
        and not isinstance(overlap, bool)
        and 0 <= overlap < chunk_size,
        "chunking.overlap must be a non-negative integer smaller than chunk_size",
    )

    raw_documents = raw.get("documents")
    _require(
        isinstance(raw_documents, list) and raw_documents,
        "documents must be a non-empty list",
    )
    documents: list[EvalDocument] = []
    document_ids: set[str] = set()
    for position, entry in enumerate(raw_documents):
        _require(isinstance(entry, dict), f"documents[{position}] must be an object")
        document_id = entry.get("document_id")
        source_path = entry.get("source_path")
        filename = entry.get("filename")
        _require(
            _non_empty_string(document_id),
            f"documents[{position}].document_id must be a non-empty string",
        )
        _require(
            document_id not in document_ids,
            f"duplicate document_id: {document_id}",
        )
        _require(
            _non_empty_string(source_path),
            f"documents[{position}].source_path must be a non-empty string",
        )
        _require(
            _non_empty_string(filename),
            f"documents[{position}].filename must be a non-empty string",
        )
        document_ids.add(document_id)
        documents.append(
            EvalDocument(
                document_id=document_id,
                source_path=source_path,
                filename=filename,
            )
        )

    raw_cases = raw.get("cases")
    _require(isinstance(raw_cases, list), "cases must be a list")
    cases: list[EvalCase] = []
    case_ids: set[str] = set()
    for position, entry in enumerate(raw_cases):
        _require(isinstance(entry, dict), f"cases[{position}] must be an object")
        required = (
            "id",
            "category",
            "question",
            "expected_keywords",
            "acceptable_keywords",
            "expected_source",
            "expected_refusal",
        )
        for key in required:
            _require(key in entry, f"cases[{position}] is missing {key}")

        case_id = entry["id"]
        category = entry["category"]
        question = entry["question"]
        _require(
            _non_empty_string(case_id),
            f"cases[{position}].id must be a non-empty string",
        )
        _require(case_id not in case_ids, f"duplicate case id: {case_id}")
        _require(
            isinstance(category, str) and category in CATEGORIES,
            f"cases[{position}].category must be one of {', '.join(CATEGORIES)}",
        )
        _require(
            _non_empty_string(question),
            f"cases[{position}].question must be a non-empty string",
        )

        expected_keywords = _string_list(
            entry["expected_keywords"],
            f"cases[{position}].expected_keywords",
        )
        acceptable_keywords = _string_list(
            entry["acceptable_keywords"],
            f"cases[{position}].acceptable_keywords",
        )

        raw_source = entry["expected_source"]
        raw_refusal = entry["expected_refusal"]
        expected_source: ExpectedSource | None = None
        expected_refusal: ExpectedRefusal | None = None

        if category == "unanswerable":
            _require(
                raw_source is None,
                f"cases[{position}].expected_source must be null for unanswerable cases",
            )
            _require(
                isinstance(raw_refusal, dict),
                f"cases[{position}].expected_refusal must be an object for unanswerable cases",
            )
            exact_answer = raw_refusal.get("exact_answer")
            sources_empty = raw_refusal.get("sources_empty")
            _require(
                exact_answer == refusal,
                f"cases[{position}].expected_refusal.exact_answer must equal the top-level refusal",
            )
            _require(
                sources_empty is True,
                f"cases[{position}].expected_refusal.sources_empty must be true",
            )
            _require(
                not expected_keywords and not acceptable_keywords,
                f"cases[{position}] unanswerable cases must not define keywords",
            )
            expected_refusal = ExpectedRefusal(
                exact_answer=exact_answer,
                sources_empty=True,
            )
        else:
            _require(
                raw_refusal is None,
                f"cases[{position}].expected_refusal must be null for graded-answer cases",
            )
            _require(
                bool(expected_keywords or acceptable_keywords),
                f"cases[{position}] must define at least one expected or acceptable keyword",
            )
            _require(
                isinstance(raw_source, dict),
                f"cases[{position}].expected_source must be an object",
            )
            source_document_id = raw_source.get("document_id")
            source_chunk_index = raw_source.get("chunk_index")
            source_sha = raw_source.get("chunk_sha256", "")
            _require(
                isinstance(source_document_id, str)
                and source_document_id in document_ids,
                f"cases[{position}].expected_source.document_id must be declared in documents",
            )
            _require(
                isinstance(source_chunk_index, int)
                and not isinstance(source_chunk_index, bool)
                and source_chunk_index >= 0,
                f"cases[{position}].expected_source.chunk_index must be a non-negative integer",
            )
            _require(
                isinstance(source_sha, str)
                and (not source_sha or _is_sha256(source_sha)),
                f"cases[{position}].expected_source.chunk_sha256 must be a lowercase SHA-256 digest",
            )
            expected_source = ExpectedSource(
                document_id=source_document_id,
                chunk_index=source_chunk_index,
                chunk_sha256=source_sha,
            )

        case_ids.add(case_id)
        cases.append(
            EvalCase(
                id=case_id,
                category=category,
                question=question.strip(),
                expected_keywords=expected_keywords,
                acceptable_keywords=acceptable_keywords,
                expected_source=expected_source,
                expected_refusal=expected_refusal,
            )
        )

    _require(
        len(cases) == EXPECTED_TOTAL_CASES,
        f"answer set must contain exactly {EXPECTED_TOTAL_CASES} cases",
    )
    counts = Counter(case.category for case in cases)
    for category, expected_count in EXPECTED_CATEGORY_COUNTS.items():
        _require(
            counts[category] == expected_count,
            f"answer set must contain exactly {expected_count} {category} cases",
        )

    return EvalSet(
        cases=tuple(cases),
        documents=tuple(documents),
        refusal=refusal,
        chunk_size=chunk_size,
        overlap=overlap,
    )


# ---------------------------------------------------------------------------
# Deterministic grading
# ---------------------------------------------------------------------------


def _normalize_keyword_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def keyword_present(answer: str, case: EvalCase) -> bool:
    """Whether any expected/acceptable keyword appears in the answer."""
    normalized_answer = _normalize_keyword_text(answer)
    terms = (*case.expected_keywords, *case.acceptable_keywords)
    return any(
        _normalize_keyword_text(term) in normalized_answer
        for term in terms
        if term.strip()
    )


def expected_source_cited(
    sources: Iterable[AnswerSource],
    expected: ExpectedSource | None,
) -> bool:
    """Whether the returned sources include the exact expected chunk."""
    if expected is None:
        return False
    return any(
        source.document_id == expected.document_id
        and source.chunk_index == expected.chunk_index
        for source in sources
    )


def grade_case(case: EvalCase, response: AskResult) -> CaseOutcome:
    """Grade one response using the fixed category-specific rules."""
    outcome = CaseOutcome(case=case, response=response)

    if response.error is not None:
        outcome.reason = response.error
        return outcome

    if case.category == "unanswerable":
        expected = case.expected_refusal
        assert expected is not None
        outcome.refusal_ok = response.answer == expected.exact_answer
        outcome.sources_empty_ok = (len(response.sources) == 0) == expected.sources_empty
        outcome.passed = outcome.refusal_ok and outcome.sources_empty_ok
        failures: list[str] = []
        if not outcome.refusal_ok:
            failures.append("answer is not the exact refusal")
        if not outcome.sources_empty_ok:
            failures.append("sources is not empty")
        outcome.reason = "ok" if outcome.passed else "; ".join(failures)
        return outcome

    outcome.keyword_ok = keyword_present(response.answer, case)
    outcome.source_ok = expected_source_cited(
        response.sources,
        case.expected_source,
    )
    outcome.passed = bool(outcome.keyword_ok and outcome.source_ok)
    failures = []
    if not outcome.keyword_ok:
        failures.append("expected keyword missing")
    if not outcome.source_ok:
        assert case.expected_source is not None
        failures.append(
            "expected source not cited "
            f"({case.expected_source.document_id}#{case.expected_source.chunk_index})"
        )
    outcome.reason = "ok" if outcome.passed else "; ".join(failures)
    return outcome


def evaluate_cases(
    eval_set: EvalSet,
    ask: Any,
    *,
    delay_seconds: float = 0.0,
) -> list[CaseOutcome]:
    """Run every case through ``ask`` and grade it, capturing per-case errors.

    ``ask`` is a callable taking :class:`EvalCase` and returning
    :class:`AskResult`. Errors raised by the callable are converted into a
    failed outcome with a safe error string so one failure cannot abort the run.
    """
    outcomes: list[CaseOutcome] = []
    for position, case in enumerate(eval_set.cases):
        if position > 0 and delay_seconds > 0:
            time.sleep(delay_seconds)
        try:
            response = ask(case)
        except Exception as exc:  # noqa: BLE001 - report per-case failure safely
            response = AskResult(
                error=f"evaluation error: {type(exc).__name__}"
            )
        outcomes.append(grade_case(case, response))
    return outcomes


def summarize(outcomes: Sequence[CaseOutcome]) -> dict[str, Any]:
    """Compute overall and per-category pass counts and rates."""
    total = len(outcomes)
    passed = sum(1 for outcome in outcomes if outcome.passed)

    categories: dict[str, dict[str, Any]] = {}
    for category in CATEGORIES:
        selected = [outcome for outcome in outcomes if outcome.case.category == category]
        category_passed = sum(1 for outcome in selected if outcome.passed)
        category_total = len(selected)
        categories[category] = {
            "total": category_total,
            "passed": category_passed,
            "failed": category_total - category_passed,
            "pass_rate": (category_passed / category_total) if category_total else 0.0,
        }

    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": (passed / total) if total else 0.0,
        "categories": categories,
    }


# ---------------------------------------------------------------------------
# HTTP client and environment configuration
# ---------------------------------------------------------------------------


def _redact(text: str, secrets_to_redact: Iterable[str]) -> str:
    redacted = text
    for secret in secrets_to_redact:
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    return re.sub(r"(?i)\bBearer\s+\S+", "Bearer [REDACTED]", redacted)


def _safe_snippet(text: str, limit: int = 300) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "..."


def _error_detail_from_body(raw: bytes) -> str:
    try:
        payload = json.loads(raw.decode("utf-8", errors="replace"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return "non-JSON error response"
    if isinstance(payload, dict):
        detail = payload.get("detail", payload)
    else:
        detail = payload
    if isinstance(detail, str):
        return _safe_snippet(detail)
    if isinstance(detail, list):
        fields = [
            item.get("msg")
            for item in detail
            if isinstance(item, dict) and isinstance(item.get("msg"), str)
        ]
        if fields:
            return _safe_snippet("; ".join(fields))
    return "request failed"


def _request_json(
    url: str,
    *,
    method: str,
    data: bytes | None,
    headers: dict[str, str],
    timeout: float,
    secrets_to_redact: Iterable[str],
) -> tuple[int, dict[str, Any]]:
    """Perform one HTTP request and return parsed JSON or a redacted ApiError."""
    secrets = tuple(secrets_to_redact)
    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = int(getattr(response, "status", 200))
            raw = response.read(2_000_000)
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read(16_384)
        except Exception:  # noqa: BLE001 - never let body reading mask status
            raw = b""
        detail = _redact(_error_detail_from_body(raw), secrets)
        raise ApiError(f"HTTP {exc.code}: {detail}") from None
    except (TimeoutError, socket.timeout):
        raise ApiError(f"request timed out after {timeout:g}s") from None
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, (TimeoutError, socket.timeout)):
            raise ApiError(f"request timed out after {timeout:g}s") from None
        safe_reason = _redact(_safe_snippet(str(reason)), secrets)
        raise ApiError(f"request failed: {safe_reason}") from None
    except OSError as exc:
        safe_reason = _redact(_safe_snippet(str(exc)), secrets)
        raise ApiError(f"request failed: {safe_reason}") from None

    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ApiError("response was not valid JSON") from None
    if not isinstance(payload, dict):
        raise ApiError("response JSON was not an object")
    return status, payload


def normalize_base_url(value: str) -> str:
    """Validate and normalize the API base URL without credentials."""
    candidate = value.strip().rstrip("/")
    if not candidate:
        raise EvalConfigurationError("API base URL must not be empty")
    parsed = urllib.parse.urlsplit(candidate)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise EvalConfigurationError(
            "API base URL must be an http:// or https:// URL"
        )
    if parsed.username is not None or parsed.password is not None:
        raise EvalConfigurationError(
            "API base URL must not contain embedded credentials"
        )
    return candidate


def resolve_base_url(explicit: str | None) -> str:
    candidate = (explicit or "").strip()
    if not candidate:
        for env_var in BASE_URL_ENV_VARS:
            value = os.getenv(env_var, "").strip()
            if value:
                candidate = value
                break
    return normalize_base_url(candidate or DEFAULT_BASE_URL)


def resolve_timeout(explicit: str | None) -> float:
    raw = explicit if explicit is not None else os.getenv(TIMEOUT_ENV_VAR, "")
    raw = (raw or "").strip()
    if not raw:
        return DEFAULT_TIMEOUT_SECONDS
    try:
        timeout = float(raw)
    except ValueError:
        raise EvalConfigurationError(
            f"{TIMEOUT_ENV_VAR} must be a positive number of seconds"
        ) from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise EvalConfigurationError(
            f"{TIMEOUT_ENV_VAR} must be a positive number of seconds"
        )
    return timeout


def resolve_delay(explicit: str | None) -> float:
    raw = explicit if explicit is not None else os.getenv(DELAY_ENV_VAR, "")
    raw = (raw or "").strip()
    if not raw:
        return DEFAULT_DELAY_SECONDS
    try:
        delay = float(raw)
    except ValueError:
        raise EvalConfigurationError(
            f"{DELAY_ENV_VAR} must be a non-negative number of seconds"
        ) from None
    if not math.isfinite(delay) or delay < 0:
        raise EvalConfigurationError(
            f"{DELAY_ENV_VAR} must be a non-negative number of seconds"
        )
    return delay


def resolve_credentials() -> tuple[str, str]:
    email = os.getenv(EMAIL_ENV_VAR, "").strip()
    password = os.getenv(PASSWORD_ENV_VAR, "")
    if not email or not password:
        raise EvalConfigurationError(
            f"{EMAIL_ENV_VAR} and {PASSWORD_ENV_VAR} must be set; "
            "credentials are never hardcoded"
        )
    return email, password


def login(
    base_url: str,
    *,
    email: str,
    password: str,
    timeout: float,
) -> str:
    """Authenticate through the existing OAuth2 password form endpoint."""
    body = urllib.parse.urlencode(
        {"username": email, "password": password}
    ).encode("utf-8")
    _, payload = _request_json(
        f"{base_url}/auth/login",
        method="POST",
        data=body,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        timeout=timeout,
        secrets_to_redact=(password,),
    )
    token = payload.get("access_token")
    if not isinstance(token, str) or not token.strip():
        raise ApiError("login response did not include an access token")
    return token


def ask_endpoint(
    base_url: str,
    *,
    token: str,
    case: EvalCase,
    timeout: float,
) -> AskResult:
    """Call ``POST /ask`` for one case and parse its response safely."""
    body = json.dumps({"question": case.question}).encode("utf-8")
    try:
        status, payload = _request_json(
            f"{base_url}/ask",
            method="POST",
            data=body,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            timeout=timeout,
            secrets_to_redact=(token,),
        )
    except ApiError as exc:
        return AskResult(error=str(exc))

    answer = payload.get("answer")
    raw_sources = payload.get("sources")
    prompt_version = payload.get("prompt_version", "")
    latency_ms = payload.get("latency_ms")
    if not isinstance(answer, str):
        return AskResult(
            http_status=status,
            error="response did not include a string answer",
        )
    if not isinstance(raw_sources, list):
        return AskResult(
            answer=answer,
            http_status=status,
            error="response did not include a sources list",
        )

    sources: list[AnswerSource] = []
    for entry in raw_sources:
        if not isinstance(entry, dict):
            return AskResult(
                answer=answer,
                http_status=status,
                error="response contained a malformed source",
            )
        document_id = entry.get("document_id")
        chunk_index = entry.get("chunk_index")
        snippet = entry.get("snippet", "")
        if (
            not isinstance(document_id, str)
            or not document_id
            or not isinstance(chunk_index, int)
            or isinstance(chunk_index, bool)
            or chunk_index < 0
            or not isinstance(snippet, str)
        ):
            return AskResult(
                answer=answer,
                http_status=status,
                error="response contained a malformed source",
            )
        sources.append(
            AnswerSource(
                document_id=document_id,
                chunk_index=chunk_index,
                snippet=snippet,
            )
        )

    return AskResult(
        answer=answer,
        sources=sources,
        prompt_version=prompt_version if isinstance(prompt_version, str) else "",
        latency_ms=latency_ms if isinstance(latency_ms, int) else None,
        http_status=status,
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _format_sources(sources: Sequence[AnswerSource]) -> str:
    if not sources:
        return "<none>"
    return ", ".join(
        f"{source.document_id}#{source.chunk_index}" for source in sources
    )


def format_report(eval_set: EvalSet, outcomes: Sequence[CaseOutcome]) -> str:
    """Render overall/category rates, per-case results, and failure details."""
    summary = summarize(outcomes)
    lines = [
        "Answer evaluation",
        f"  cases: {summary['total']}",
        (
            "  overall: "
            f"{summary['passed']}/{summary['total']} passed "
            f"({summary['pass_rate'] * 100:.1f}%)"
        ),
    ]
    for category in CATEGORIES:
        stats = summary["categories"][category]
        lines.append(
            f"  {category}: {stats['passed']}/{stats['total']} passed "
            f"({stats['pass_rate'] * 100:.1f}%)"
        )

    lines.extend(["", "Per-case results:"])
    for outcome in outcomes:
        case = outcome.case
        status = "PASS" if outcome.passed else "FAIL"
        answer_preview = _safe_snippet(outcome.response.answer, 140) or "<no answer>"
        lines.append(
            f"{status} {case.id} [{case.category}] {outcome.reason} | "
            f"sources={_format_sources(outcome.response.sources)} | "
            f"answer={answer_preview!r}"
        )

    failures = [outcome for outcome in outcomes if not outcome.passed]
    lines.append("")
    if not failures:
        lines.append("Failures (0): every case passed.")
        return "\n".join(lines)

    lines.append(f"Failures ({len(failures)}):")
    for outcome in failures:
        case = outcome.case
        lines.append("")
        lines.append(f"[{case.id}] {case.category}: {case.question}")
        lines.append(f"  reason: {outcome.reason}")
        if case.expected_source is not None:
            lines.append(
                "  expected source: "
                f"{case.expected_source.document_id}#"
                f"{case.expected_source.chunk_index}"
            )
        if case.expected_refusal is not None:
            lines.append(
                f"  expected refusal: {case.expected_refusal.exact_answer!r} "
                "with sources=[]"
            )
        if outcome.response.answer:
            lines.append(f"  actual answer: {outcome.response.answer}")
        lines.append(f"  actual sources: {_format_sources(outcome.response.sources)}")
        if outcome.response.prompt_version:
            lines.append(f"  prompt_version: {outcome.response.prompt_version}")
        if outcome.response.latency_ms is not None:
            lines.append(f"  latency_ms: {outcome.response.latency_ms}")
    return "\n".join(lines)


def outcome_to_json(outcome: CaseOutcome) -> dict[str, Any]:
    """Serialize one outcome for optional machine-readable reporting (no secrets)."""
    case = outcome.case
    return {
        "id": case.id,
        "category": case.category,
        "question": case.question,
        "passed": outcome.passed,
        "reason": outcome.reason,
        "checks": {
            "keyword_ok": outcome.keyword_ok,
            "source_ok": outcome.source_ok,
            "refusal_ok": outcome.refusal_ok,
            "sources_empty_ok": outcome.sources_empty_ok,
        },
        "expected_source": (
            {
                "document_id": case.expected_source.document_id,
                "chunk_index": case.expected_source.chunk_index,
            }
            if case.expected_source is not None
            else None
        ),
        "expected_refusal": (
            case.expected_refusal.exact_answer
            if case.expected_refusal is not None
            else None
        ),
        "response": {
            "answer": outcome.response.answer,
            "sources": [
                {
                    "document_id": source.document_id,
                    "chunk_index": source.chunk_index,
                    "snippet": source.snippet,
                }
                for source in outcome.response.sources
            ],
            "prompt_version": outcome.response.prompt_version,
            "latency_ms": outcome.response.latency_ms,
            "http_status": outcome.response.http_status,
            "error": outcome.response.error,
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--answer-set",
        type=Path,
        default=ANSWER_SET_PATH,
        help="Path to answer_set.json",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help=(
            "API base URL (overrides TASKFLOW_EVAL_BASE_URL / "
            "TASKFLOW_BASE_URL; default http://127.0.0.1:8000)"
        ),
    )
    parser.add_argument(
        "--timeout",
        default=None,
        help=(
            "Per-request HTTP timeout in seconds "
            "(overrides TASKFLOW_EVAL_TIMEOUT; default 30)"
        ),
    )
    parser.add_argument(
        "--delay",
        default=None,
        help=(
            "Optional pause in seconds between cases "
            "(overrides TASKFLOW_EVAL_DELAY; default 0)"
        ),
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        default=None,
        help="Optional path to write a machine-readable report (no credentials).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        eval_set = load_answer_set(args.answer_set)
    except EvalDataError as exc:
        print(f"Answer evaluation data error: {exc}", file=sys.stderr)
        return 2

    try:
        base_url = resolve_base_url(args.base_url)
        timeout = resolve_timeout(args.timeout)
        delay = resolve_delay(args.delay)
        email, password = resolve_credentials()
    except EvalConfigurationError as exc:
        print(
            f"Cannot run answer evaluation: {exc}",
            file=sys.stderr,
        )
        return 2

    try:
        token = login(
            base_url,
            email=email,
            password=password,
            timeout=timeout,
        )
    except ApiError as exc:
        print(f"Login failed against {base_url}: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - safe top-level login boundary
        message = _redact(str(exc), (password,))
        print(
            f"Login failed against {base_url}: "
            f"{type(exc).__name__}: {_safe_snippet(message)}",
            file=sys.stderr,
        )
        return 2

    outcomes = evaluate_cases(
        eval_set,
        lambda case: ask_endpoint(
            base_url,
            token=token,
            case=case,
            timeout=timeout,
        ),
        delay_seconds=delay,
    )

    report = format_report(eval_set, outcomes)
    print(report)

    if args.json_report is not None:
        summary = summarize(outcomes)
        payload = {
            "base_url": base_url,
            "summary": summary,
            "cases": [outcome_to_json(outcome) for outcome in outcomes],
        }
        try:
            args.json_report.parent.mkdir(parents=True, exist_ok=True)
            args.json_report.write_text(
                json.dumps(payload, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            print(
                f"Could not write JSON report: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 1

    return 0 if all(outcome.passed for outcome in outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
