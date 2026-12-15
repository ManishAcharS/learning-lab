"""Recall@k benchmark for TaskFlow's real similarity retrieval.

The benchmark replays a fixed set of question-to-source-chunk examples through
:func:`app.ai.retrieval.retrieve`, the same function the ``POST /search``
endpoint calls. It reports Recall@1, Recall@3, and Recall@5 and prints the
retrieved chunk IDs and text for every question that was not ranked first.

Design
------
* Documents are seeded from real repository files with the production
  normalizer, chunker, and :class:`~embedding_service.EmbeddingService`, so the
  stored chunks are byte-identical to what ingestion would produce.
* Every expected chunk is verified by SHA-256 before retrieval runs, so a stale
  or edited source file fails loudly instead of silently distorting the score.
* Retrieval is called with the same ``user_id`` that owns the seeded documents.
  No retrieval logic is modified, bypassed, or mocked.
* A real run needs PostgreSQL with pgvector, ``GEMINI_API_KEY``, and network
  access for embeddings. There is no SQLite fallback and no fabricated score.

Usage
-----
Set ``TASKFLOW_EVAL_POSTGRES_URL`` (or ``TASKFLOW_TEST_POSTGRES_URL``) to a
PostgreSQL database with the ``vector`` extension available, export
``GEMINI_API_KEY``, then::

    python evals/run_retrieval_eval.py --seed

``--seed`` ingests the source documents once and is idempotent. Later runs can
omit it when the corpus is already present::

    python evals/run_retrieval_eval.py

Exit codes: ``0`` success, ``1`` benchmark data/retrieval failure, ``2``
missing configuration or unsupported backend.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sqlalchemy import create_engine, select, text  # noqa: E402
from sqlalchemy.engine import Engine  # noqa: E402
from sqlalchemy.orm import Session, sessionmaker  # noqa: E402

from app.ai.ingest import (  # noqa: E402
    INGEST_STATUS_COMPLETED,
    ingest_document_text,
)
from app.ai.retrieval import RetrievedChunk, retrieve  # noqa: E402
from database import Base, normalize_database_url  # noqa: E402
from embedding_service import EmbeddingService  # noqa: E402
from models import Document, DocumentChunk, User  # noqa: E402
from security import hash_password  # noqa: E402

EVAL_SET_PATH = REPO_ROOT / "evals" / "retrieval_set.json"
RECALL_KS: tuple[int, ...] = (1, 3, 5)
MAX_RANK = max(RECALL_KS)
EVAL_USER_EMAIL = "retrieval-eval@taskflow.local"
EVAL_USER_PASSWORD = "RetrievalEvalOnly123!"
DATABASE_URL_ENV_VARS = (
    "TASKFLOW_EVAL_POSTGRES_URL",
    "TASKFLOW_TEST_POSTGRES_URL",
    "DATABASE_URL",
)
REQUIRED_QUESTION_FIELDS = (
    "id",
    "question",
    "expected_document_id",
    "expected_chunk_index",
    "expected_chunk_sha256",
)


class EvalDataError(ValueError):
    """The evaluation set is missing, malformed, or internally inconsistent."""


class EvalConfigurationError(RuntimeError):
    """The environment cannot run a real retrieval evaluation."""


class SearchResult(Protocol):
    """The subset of a retrieval result the benchmark ranks."""

    document_id: str
    chunk_index: int
    text: str
    similarity: float


@dataclass(frozen=True, slots=True)
class EvalExample:
    """One question and the single chunk that must contain its answer."""

    id: str
    question: str
    expected_document_id: str
    expected_chunk_index: int
    expected_chunk_sha256: str


@dataclass(frozen=True, slots=True)
class EvalDocument:
    """One source document referenced by the evaluation set."""

    document_id: str
    source_path: str
    filename: str


@dataclass(frozen=True, slots=True)
class EvalSet:
    """A validated evaluation set."""

    questions: tuple[EvalExample, ...]
    documents: tuple[EvalDocument, ...]
    chunk_size: int
    overlap: int


@dataclass(slots=True)
class QuestionOutcome:
    """Retrieval results and rank for one question."""

    example: EvalExample
    results: list[SearchResult] = field(default_factory=list)
    rank: int | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Validation and pure scoring (covered by offline unit tests)
# ---------------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvalDataError(message)


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def load_eval_set(path: Path = EVAL_SET_PATH) -> EvalSet:
    """Load and validate the evaluation set.

    Raises:
        EvalDataError: The file is missing, not valid JSON, has an unsupported
            version, contains malformed fields, or has duplicate identifiers.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise EvalDataError(f"evaluation set not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise EvalDataError(f"evaluation set is not valid JSON: {exc}") from exc

    _require(isinstance(raw, dict), "evaluation set must be a JSON object")
    _require(raw.get("version") == 1, "unsupported evaluation set version")

    chunking = raw.get("chunking")
    _require(isinstance(chunking, dict), "chunking must be an object")
    chunk_size = chunking.get("chunk_size")
    overlap = chunking.get("overlap")
    _require(
        isinstance(chunk_size, int) and not isinstance(chunk_size, bool) and chunk_size > 0,
        "chunking.chunk_size must be a positive integer",
    )
    _require(
        isinstance(overlap, int)
        and not isinstance(overlap, bool)
        and 0 <= overlap < chunk_size,
        "chunking.overlap must be a non-negative integer smaller than chunk_size",
    )

    raw_documents = raw.get("documents")
    _require(isinstance(raw_documents, list) and raw_documents, "documents must be a non-empty list")
    documents: list[EvalDocument] = []
    document_ids: set[str] = set()
    for position, entry in enumerate(raw_documents):
        _require(isinstance(entry, dict), f"documents[{position}] must be an object")
        document_id = entry.get("document_id")
        source_path = entry.get("source_path")
        filename = entry.get("filename")
        _require(
            isinstance(document_id, str) and document_id.strip(),
            f"documents[{position}].document_id must be a non-empty string",
        )
        _require(
            document_id not in document_ids,
            f"duplicate document_id: {document_id}",
        )
        _require(
            isinstance(source_path, str) and source_path.strip(),
            f"documents[{position}].source_path must be a non-empty string",
        )
        _require(
            isinstance(filename, str) and filename.strip(),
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

    raw_questions = raw.get("questions")
    _require(
        isinstance(raw_questions, list) and raw_questions,
        "questions must be a non-empty list",
    )
    questions: list[EvalExample] = []
    question_ids: set[str] = set()
    for position, entry in enumerate(raw_questions):
        _require(isinstance(entry, dict), f"questions[{position}] must be an object")
        for required in REQUIRED_QUESTION_FIELDS:
            _require(required in entry, f"questions[{position}] is missing {required}")
        question_id = entry["id"]
        question = entry["question"]
        expected_document_id = entry["expected_document_id"]
        expected_chunk_index = entry["expected_chunk_index"]
        expected_sha = entry["expected_chunk_sha256"]

        _require(
            isinstance(question_id, str) and question_id.strip(),
            f"questions[{position}].id must be a non-empty string",
        )
        _require(question_id not in question_ids, f"duplicate question id: {question_id}")
        _require(
            isinstance(question, str) and question.strip(),
            f"questions[{position}].question must be a non-empty string",
        )
        _require(
            isinstance(expected_document_id, str)
            and expected_document_id in document_ids,
            f"questions[{position}].expected_document_id is not declared in documents",
        )
        _require(
            isinstance(expected_chunk_index, int)
            and not isinstance(expected_chunk_index, bool)
            and expected_chunk_index >= 0,
            f"questions[{position}].expected_chunk_index must be a non-negative integer",
        )
        _require(
            isinstance(expected_sha, str) and _is_sha256(expected_sha),
            f"questions[{position}].expected_chunk_sha256 must be a lowercase SHA-256 hex digest",
        )
        question_ids.add(question_id)
        questions.append(
            EvalExample(
                id=question_id,
                question=question,
                expected_document_id=expected_document_id,
                expected_chunk_index=expected_chunk_index,
                expected_chunk_sha256=expected_sha,
            )
        )

    return EvalSet(
        questions=tuple(questions),
        documents=tuple(documents),
        chunk_size=chunk_size,
        overlap=overlap,
    )


def expected_key(example: EvalExample) -> tuple[str, int]:
    """The stable identity of an expected chunk."""
    return (example.expected_document_id, example.expected_chunk_index)


def ranked_keys(results: Iterable[SearchResult]) -> list[tuple[str, int]]:
    """Return unique ``(document_id, chunk_index)`` keys in rank order.

    Retrieval should not return duplicates, but repeated IDs must not push a
    relevant chunk further down the ranking. The first occurrence wins.
    """
    ordered: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for result in results:
        key = (result.document_id, result.chunk_index)
        if key not in seen:
            seen.add(key)
            ordered.append(key)
    return ordered


def first_relevant_rank(results: Iterable[SearchResult], example: EvalExample) -> int | None:
    """Return the 1-based rank of the expected chunk, or ``None`` if absent."""
    target = expected_key(example)
    for rank, key in enumerate(ranked_keys(results), start=1):
        if key == target:
            return rank
    return None


def recall_at(results: Iterable[SearchResult], example: EvalExample, k: int) -> bool:
    """Whether the expected chunk appears at rank ``k`` or better."""
    if k <= 0:
        raise ValueError("k must be positive")
    rank = first_relevant_rank(results, example)
    return rank is not None and rank <= k


def recall_summary(outcomes: Sequence[QuestionOutcome], ks: Sequence[int] = RECALL_KS) -> dict[int, float]:
    """Compute mean Recall@k over all questions.

    Retrieval errors and missing chunks count as misses. An empty outcome set
    yields ``0.0`` for every k rather than raising or dividing by zero.
    """
    total = len(outcomes)
    summary: dict[int, float] = {}
    for k in ks:
        if k <= 0:
            raise ValueError("k must be positive")
        if total == 0:
            summary[k] = 0.0
            continue
        hits = sum(
            1
            for outcome in outcomes
            if outcome.error is None and recall_at(outcome.results, outcome.example, k)
        )
        summary[k] = hits / total
    return summary


# ---------------------------------------------------------------------------
# Real retrieval execution
# ---------------------------------------------------------------------------


async def evaluate(
    eval_set: EvalSet,
    search: Callable[[EvalExample], Awaitable[Sequence[SearchResult]]],
) -> list[QuestionOutcome]:
    """Run every question through ``search`` and record its outcome.

    A retrieval exception is captured per question so one provider or database
    error does not abort the rest of the benchmark.
    """
    outcomes: list[QuestionOutcome] = []
    for example in eval_set.questions:
        outcome = QuestionOutcome(example=example)
        try:
            results = list(await search(example))
        except Exception as exc:  # noqa: BLE001 - report per-question failure
            outcome.error = f"{type(exc).__name__}: {exc}"
        else:
            outcome.results = results
            outcome.rank = first_relevant_rank(results, example)
        outcomes.append(outcome)
    return outcomes


def _short(text: str, limit: int = 280) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "…"


def format_failure(outcome: QuestionOutcome) -> str:
    """Render one failed question with its retrieved chunks and text."""
    lines = [
        f"[{outcome.example.id}] {outcome.example.question}",
        (
            "  expected: "
            f"{outcome.example.expected_document_id} "
            f"chunk_index={outcome.example.expected_chunk_index} "
            f"sha256={outcome.example.expected_chunk_sha256[:12]}…"
        ),
    ]
    if outcome.error is not None:
        lines.append(f"  retrieval error: {outcome.error}")
        return "\n".join(lines)
    if outcome.rank is None:
        lines.append("  expected chunk was not returned")
    else:
        lines.append(f"  expected chunk rank: {outcome.rank}")
    if not outcome.results:
        lines.append("  retrieved: <none>")
        return "\n".join(lines)
    for rank, result in enumerate(outcome.results, start=1):
        lines.append(
            f"  {rank}. {result.document_id} chunk_index={result.chunk_index} "
            f"similarity={result.similarity:.4f}"
        )
        lines.append(f"     {_short(result.text)}")
    return "\n".join(lines)


def format_report(eval_set: EvalSet, outcomes: Sequence[QuestionOutcome]) -> str:
    """Build the readable per-question table and failure details."""
    summary = recall_summary(outcomes)
    lines = [
        "Retrieval evaluation",
        f"  questions: {len(outcomes)}",
        f"  documents: {len(eval_set.documents)}",
        "  " + "  ".join(f"Recall@{k}: {summary[k]:.3f}" for k in RECALL_KS),
        "",
        f"{'id':<5} {'rank':>4} {'R@1':>4} {'R@3':>4} {'R@5':>4}  question",
        "-" * 96,
    ]
    for outcome in outcomes:
        rank = "-" if outcome.rank is None else str(outcome.rank)
        flags = [
            "yes" if outcome.error is None and recall_at(outcome.results, outcome.example, k) else "no"
            for k in RECALL_KS
        ]
        lines.append(
            f"{outcome.example.id:<5} {rank:>4} {flags[0]:>4} {flags[1]:>4} {flags[2]:>4}  "
            f"{_short(outcome.example.question, 52)}"
        )

    failures = [outcome for outcome in outcomes if outcome.rank != 1]
    lines.append("")
    if failures:
        lines.append(f"Failures ({len(failures)}):")
        for outcome in failures:
            lines.append("")
            lines.append(format_failure(outcome))
    else:
        lines.append("Failures (0): every expected chunk ranked first.")
    return "\n".join(lines)


def resolve_database_url(explicit: str | None) -> str:
    """Return a PostgreSQL URL or raise a clear configuration error."""
    candidate = (explicit or "").strip()
    if not candidate:
        for env_var in DATABASE_URL_ENV_VARS:
            value = os.getenv(env_var, "").strip()
            if value:
                candidate = value
                break
    if not candidate:
        raise EvalConfigurationError(
            "No PostgreSQL URL configured. Set TASKFLOW_EVAL_POSTGRES_URL "
            "(or TASKFLOW_TEST_POSTGRES_URL / DATABASE_URL) to a database with "
            "the pgvector extension."
        )
    normalized = normalize_database_url(candidate)
    if not normalized.startswith("postgresql"):
        raise EvalConfigurationError(
            "Retrieval evaluation requires PostgreSQL with pgvector; refusing "
            f"to run against {normalized.split(':', 1)[0]!r}."
        )
    return normalized


def build_embedding_service() -> EmbeddingService:
    """Build the production embedding service from environment configuration."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise EvalConfigurationError(
            "GEMINI_API_KEY is not set; embeddings cannot be produced."
        )
    model = (
        os.getenv("GEMINI_EMBEDDING_MODEL", "").strip() or _default_embedding_model()
    )
    return EmbeddingService(api_key=api_key, model=model)


def _default_embedding_model() -> str:
    from embedding_config import DEFAULT_EMBEDDING_MODEL

    return DEFAULT_EMBEDDING_MODEL


def ensure_eval_user(session: Session) -> User:
    """Return the dedicated benchmark owner, creating it once if needed."""
    user = session.scalar(select(User).where(User.email == EVAL_USER_EMAIL))
    if user is None:
        user = User(
            email=EVAL_USER_EMAIL,
            hashed_password=hash_password(EVAL_USER_PASSWORD),
        )
        session.add(user)
        session.commit()
        session.refresh(user)
    return user


async def seed_corpus(
    session: Session,
    eval_set: EvalSet,
    *,
    user: User,
    embedding_service: EmbeddingService,
    source_root: Path,
) -> None:
    """Ingest the evaluation documents and attach them to the benchmark user."""
    for document in eval_set.documents:
        source = source_root / document.source_path
        if not source.is_file():
            raise EvalDataError(f"source document not found: {source}")
        await ingest_document_text(
            session,
            document_id=document.document_id,
            filename=document.filename,
            text=source.read_text(encoding="utf-8"),
            embedding_service=embedding_service,
            chunk_size=eval_set.chunk_size,
            overlap=eval_set.overlap,
        )
        stored = session.get(Document, document.document_id)
        if stored is None:
            raise EvalDataError(f"ingestion did not create {document.document_id}")
        stored.user_id = user.id
        stored.ingest_status = INGEST_STATUS_COMPLETED
        stored.ingest_error = None
    session.commit()


def verify_expected_chunks(session: Session, eval_set: EvalSet, *, user_id: int) -> None:
    """Fail loudly if any expected chunk is missing or no longer matches."""
    problems: list[str] = []
    for example in eval_set.questions:
        document = session.get(Document, example.expected_document_id)
        if document is None:
            problems.append(f"{example.id}: document {example.expected_document_id} is missing")
            continue
        if document.user_id != user_id:
            problems.append(
                f"{example.id}: document {example.expected_document_id} is not owned by the eval user"
            )
            continue
        chunk = session.scalar(
            select(DocumentChunk).where(
                DocumentChunk.document_id == example.expected_document_id,
                DocumentChunk.chunk_index == example.expected_chunk_index,
            )
        )
        if chunk is None:
            problems.append(
                f"{example.id}: {example.expected_document_id} has no chunk "
                f"{example.expected_chunk_index}"
            )
            continue
        digest = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
        if digest != example.expected_chunk_sha256:
            problems.append(
                f"{example.id}: {example.expected_document_id} chunk "
                f"{example.expected_chunk_index} changed (sha256 {digest[:12]}…, "
                f"expected {example.expected_chunk_sha256[:12]}…)"
            )
    if problems:
        raise EvalDataError("evaluation set does not match stored chunks:\n  " + "\n  ".join(problems))


def _create_engine(database_url: str) -> Engine:
    return create_engine(database_url, pool_pre_ping=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database-url", default=None, help="PostgreSQL URL (overrides env)")
    parser.add_argument(
        "--seed",
        action="store_true",
        help="Ingest the evaluation documents before searching (idempotent)",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=REPO_ROOT,
        help="Directory containing the source documents (default: repository root)",
    )
    parser.add_argument(
        "--eval-set",
        type=Path,
        default=EVAL_SET_PATH,
        help="Path to retrieval_set.json",
    )
    args = parser.parse_args(argv)

    try:
        eval_set = load_eval_set(args.eval_set)
    except EvalDataError as exc:
        print(f"Evaluation data error: {exc}", file=sys.stderr)
        return 1

    try:
        database_url = resolve_database_url(args.database_url)
        embedding_service = build_embedding_service()
    except EvalConfigurationError as exc:
        print(f"Cannot run real retrieval evaluation: {exc}", file=sys.stderr)
        return 2

    engine = _create_engine(database_url)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    async def run() -> int:
        with SessionLocal() as session:
            try:
                session.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                session.commit()
                Base.metadata.create_all(bind=engine)
                user = ensure_eval_user(session)

                if args.seed:
                    await seed_corpus(
                        session,
                        eval_set,
                        user=user,
                        embedding_service=embedding_service,
                        source_root=args.source_root,
                    )

                verify_expected_chunks(session, eval_set, user_id=user.id)
            except EvalDataError as exc:
                print(f"Evaluation data error: {exc}", file=sys.stderr)
                return 1

            document_ids = [document.document_id for document in eval_set.documents]

            async def search(example: EvalExample) -> list[RetrievedChunk]:
                return await retrieve(
                    example.question,
                    document_ids,
                    k=MAX_RANK,
                    user_id=user.id,
                    db=session,
                    embedding_service=embedding_service,
                )

            outcomes = await evaluate(eval_set, search)

        print(format_report(eval_set, outcomes))
        summary = recall_summary(outcomes)
        print("")
        print(
            "Recall summary: "
            + ", ".join(f"@{k}={summary[k]:.3f}" for k in RECALL_KS)
            + f" over {len(outcomes)} questions"
        )
        return 0

    try:
        return asyncio.run(run())
    except Exception as exc:  # noqa: BLE001 - top-level CLI error boundary
        print(f"Retrieval evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
