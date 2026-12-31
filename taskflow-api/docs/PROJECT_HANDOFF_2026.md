# TaskFlow API — final project handoff (2026)

**Handoff date:** 2026-12-31

**Repository directory:** `taskflow-api/` (branch `main`, remote `origin/main`)

**Last application-feature commit at handoff:** `25e2ebd5` —
`feat(rag): cascade-delete chunks and add document reindex endpoint`

**Release tags:** none; `v0.3.0` does not exist locally or on `origin` at handoff

This document is the end-of-year orientation for whoever continues TaskFlow in
2027. It describes the repository as actually implemented, records the
verification run during this handoff, and separates committed work from the
uncommitted migration-reconciliation work still present in the working tree.

## 1. Project overview

TaskFlow is a FastAPI task-management API that grew during 2026 into an
authenticated, multi-user project assistant. The original scope was task CRUD
with ownership checks, soft deletion, comments, filtering, searching, sorting,
and pagination. The later scope added document upload and ingestion, pgvector
retrieval, grounded answers with citations, conversation memory, streaming
answers, prompt-injection defenses, LLM usage accounting, per-user quotas, LLM
resilience controls, and document reindex/delete lifecycle handling.

The main runtime pieces are:

- **API:** FastAPI on Uvicorn, with Pydantic 2 request/response validation.
- **Persistence:** SQLAlchemy 2.x ORM. Local development defaults to SQLite
  (`taskflow.db`); Docker Compose and the Render blueprint use PostgreSQL 17.
- **Vector retrieval:** PostgreSQL with `pgvector`, `vector(3072)` chunk
  embeddings, and a hybrid cosine-plus-lexical ranking query.
- **LLM provider:** Google Gemini through the official `google-genai` SDK and
  the Interactions API. The default generation model is
  `gemini-3.5-flash-lite`; embeddings default to `gemini-embedding-001`.
- **Schema control:** Alembic revisions `0001` through `0008`. Compose and
  Render run `alembic upgrade head` before serving.
- **Browser clients:** a legacy task/assistant UI at `/` (`static/`) and a
  streaming chat UI with sources and document controls at `/frontend/`
  (`frontend/`).
- **Operations:** request correlation IDs and safe structured logs, a Render
  blueprint, a non-root Docker image, and `scripts/smoke_test.py`.

The public endpoint inventory is maintained in
[`README.md`](../README.md#endpoints); the committed machine-readable schema is
[`docs/openapi.json`](openapi.json). The architecture and evaluation detail for
the RAG path is in [`docs/rag-architecture.md`](rag-architecture.md).

### Endpoint groups

| Area | Implemented routes |
| --- | --- |
| Health | `GET /health` (database readiness check with `SELECT 1`) |
| Authentication | `POST /auth/register`, `POST /auth/login`, `GET /auth/me` |
| Tasks | `GET/POST /tasks`, `GET/PATCH/DELETE /tasks/{task_id}`, `POST /tasks/{task_id}/restore` |
| Comments | `POST/GET /tasks/{task_id}/comments` |
| Assistant compatibility | `POST /ai/ask` (authenticated provider call with validated JSON answer) |
| Documents | `POST /documents/upload`, `POST /documents/{document_id}/ingest`, document reindex and delete lifecycle routes under `/documents` |
| Retrieval and answers | `POST /search`, `POST /search/answer`, `POST /ask`, `POST /ask/stream` |
| Administration | `GET /admin/usage` (requires `users.is_admin`) |

All routes except `/health`, `/auth/register`, and `/auth/login` require a
Bearer JWT. Ownership comes from the verified JWT; client-supplied user IDs or
foreign document IDs are not trusted for authorization.

## 2. Architecture

### Request and data flow

1. Uvicorn passes HTTP traffic to the FastAPI `app` in `main.py`.
2. Request middleware resolves or generates a safe `X-Request-ID`, times the
   request, and emits one redacted completion log. Headers, cookies, query
   strings, bodies, tokens, prompts, and provider responses are not logged.
3. FastAPI validates request bodies and parameters, then resolves the JWT
   dependency. Missing, invalid, expired, or foreign credentials produce a
   controlled `401`; ownership failures produce `403` without leaking resource
   contents.
4. `get_db` opens one SQLAlchemy session per request, rolls it back on an
   endpoint exception, and closes it in `finally`.
5. Domain routes use the ORM for task/comment/document/conversation/usage data.
   AI routes call the embedding, retrieval, prompt, safety, LLM client, and usage
   layers under `app/`.
6. Responses are serialized through Pydantic models. Unexpected exceptions are
   converted to generic `500` JSON while safe diagnostics are logged server-side.

### RAG and grounded-answer pipeline

The implemented RAG flow is:

```text
upload -> extract TXT/MD/text-PDF -> normalize -> SHA-256 -> chunk (1000/100)
  -> embed chunks in batches -> store vector(3072) in PostgreSQL/pgvector
  -> question guardrails -> optional conversation memory and query rewrite
  -> embed question -> ownership-filtered hybrid retrieval (top 5)
  -> budgeted prompt with untrusted-context isolation
  -> Gemini generation -> leakage and citation validation
  -> answer plus cited sources -> conversation persistence
```

Key implementation details:

- **Upload** supports `.txt`, `.md`, and text-based `.pdf` up to 5 MiB by
  default (`TASKFLOW_DOCUMENT_MAX_BYTES` overrides the limit). Scanned PDFs
  require OCR and are rejected. Upload stores normalized text with status
  `pending`; indexing is a separate owner-initiated action.
- **Ingestion** is idempotent: re-ingesting unchanged text returns `unchanged`
  without provider calls. Changed content is embedded first and then replaces
  document chunks inside one savepoint. Job state and failure status are tracked
  and duplicate in-flight jobs are rejected.
- **Retrieval** filters `documents.user_id` in SQL before ordering and limiting.
  Ranking is cosine distance minus a bounded PostgreSQL English full-text
  lexical boost (`0.5 * ts_rank_cd(..., 32)`). `/ask` and `/ask/stream` use
  `TOP_K = 5`. Non-PostgreSQL sessions return a controlled `503`; retrieval is
  not faked on SQLite.
- **Prompting** uses versioned files in `prompts/`: `answer_v2` for grounded
  JSON answers and `answer_stream_v1` for streaming Markdown. Retrieved chunks
  are wrapped in untrusted-context and per-document delimiters. The numbered
  context budget is 2048 estimated tokens and only whole chunks are included.
- **Conversation memory** keeps at most the four most recent complete turns;
  each history message is clipped to 2000 characters before guardrail checks.
  Follow-up questions are rewritten into standalone retrieval queries with
  fallback to the original question. Missing and foreign conversations are both
  `404`.
- **Streaming** uses SSE in the order `token* -> sources -> done`, buffers
  citation markers, drops invalid citations, and emits a safe `error` event
  without persisting a partial turn on failure. The streaming UI intentionally
  sends only `{question}` because the current `done` event does not return a
  new conversation ID.
- **Safety** combines input guardrails, context isolation, response leakage
  checks for protected prompt fragments and configured canary/provider/JWT
  secrets, citation validation, and logging hygiene. These are defense-in-depth
  heuristics, not a guarantee against every prompt-injection technique.
- **LLM resilience** keeps SDK retries disabled and applies application-level
  per-attempt timeout, bounded retries for transient timeouts/`429`/`5xx`,
  optional `GEMINI_FALLBACK_MODEL`, and a process-local circuit breaker that
  opens after five consecutive failed provider operations for 60 seconds.
- **Usage accounting** records model, token counts, latency, and optional
  estimated cost per successful provider call; `GET /admin/usage` reports daily
  UTC aggregates for the last 1–90 days (default 7).
- **Quota controls** enforce per-user daily and burst limits for `/ask` using
  `usage_counters` and Alembic revision `0008_add_usage_counters`.

### Schema and migrations

Alembic revisions are the schema source of truth:

| Revision | Purpose |
| --- | --- |
| `0001_initial_schema` | Baseline users and tasks tables |
| `0002_add_task_deleted_at` | Task soft-delete timestamp |
| `0003_add_comments_table` | Task comments |
| `0004_add_document_chunks` | Documents/chunks, pgvector extension, `vector(3072)`, HNSW halfvec index |
| `0005_add_document_ingestion_jobs` | Document ownership and persistent ingestion-job state |
| `0006_add_conversation_memory` | Conversations and messages |
| `0007_add_llm_calls` | `llm_calls` accounting table and `users.is_admin` |
| `0008_add_usage_counters` | Per-user daily usage counters |

Compose and Render apply forward migrations before starting the API. Startup
`create_all()` is intended only for lightweight SQLite local/test initialization;
it cannot alter existing tables.

### Repository map

| Path | Responsibility |
| --- | --- |
| `main.py` | FastAPI app, lifespan, middleware wiring, schemas, tasks/comments/auth-compatible routes |
| `database.py` | Engine, session factory, `get_db`, database URL normalization, `init_db` |
| `models.py` | SQLAlchemy models and table constraints |
| `deps.py`, `security.py`, `rate_limit.py` | JWT authentication, password hashing, login rate limiting |
| `observability.py` | Request IDs, structured logging, redaction |
| `document_extractor.py`, `document_uploads.py` | Text/PDF extraction and upload validation |
| `text_normalization.py`, `text_chunking.py` | Deterministic normalization and chunking |
| `embedding_config.py`, `embedding_service.py`, `vector_type.py` | Embedding contract, provider batching/cache/retry, vector column type |
| `app/api/` | Route modules for search, ask, streaming ask, documents, and admin usage |
| `app/ai/` | Ingestion, retrieval, prompting, safety, sanitization, query rewrite, quotas, LLM client, usage |
| `app/services/guardrails.py` | Input screening and guardrail outcomes |
| `prompts/` | Versioned grounded-answer prompt templates |
| `tests/`, root `test_*.py` | Offline/unit, API, migration, integration-gated, UI, and eval-harness tests |
| `evals/`, `evals/results/` | Retrieval, answer, and prompt-injection datasets, runners, and dated reports |
| `frontend/`, `static/` | Streaming chat UI and legacy task/assistant UI |
| `docs/` | RAG architecture, request trace, OpenAPI, historical coverage and weekly learning logs |
| `Dockerfile`, `docker-compose.yml`, `../../render.yaml` | Container and deployment configuration |
| `scripts/smoke_test.py` | Standard-library live smoke test |

## 3. December 2026 engineering work

The month moved from the authenticated task API into a complete RAG assistant
and then hardened its operational edges. Major committed milestones:

1. **AI service and browser UI** — integrated Gemini with structured output
   validation, safe error mapping, a task dashboard, safe Markdown rendering,
   and offline fake-provider tests.
2. **Document pipeline** — added extraction, secure upload, normalization,
   chunking, batched/cached embeddings, pgvector storage, background ingestion,
   idempotent re-indexing, ownership checks, and failure states.
3. **Retrieval and grounded answers** — added SQL ownership-filtered vector
   search, versioned grounded prompts, citations, exact refusal behavior,
   `/ask`, and latency/usage metadata.
4. **Evaluation harnesses** — added fixed retrieval, answer, and injection sets
   with real-stack runners and committed dated reports.
5. **Conversation memory and streaming** — added bounded four-turn memory,
   best-effort query rewriting, atomic turn persistence, SSE `/ask/stream`,
   streaming citation filtering, and the `/frontend/` streaming client.
6. **Safety and observability** — added input guardrails, delimiter isolation,
   response canary/secret checks, history clipping before guardrail evaluation,
   request correlation, redacted logs, and documentation of the request trace.
7. **Usage, quotas, and resilience** — added token/cost tracking, admin-only
   usage aggregation, per-user `/ask` daily and burst quotas, LLM timeout/retry,
   optional fallback model, and circuit breaker.
8. **Document lifecycle** — added cascade deletion of chunks and a document
   reindex endpoint so changed documents can be re-embedded safely.

### Uncommitted work intentionally left out of this handoff commit

At handoff the working tree still contains a completed but uncommitted
migration-reconciliation change in five files:

- `alembic/versions/0007_add_llm_calls.py`
- `database.py`
- `main.py`
- `test_database.py`
- `test_migrations.py`

The change addresses databases where an earlier startup created `llm_calls`
through `create_all()` without recording revision `0007`. In online mode the
migration now inspects an existing `llm_calls` table and reuses it only when its
columns, defaults, constraints, indexes, sequence, and key relationships match
the expected schema. It adds a missing but valid `users.is_admin` column, leaves
an equivalent existing one intact, and aborts before changing anything when
drift is detected. `database.init_db()` is restricted to SQLite so PostgreSQL
schema creation remains owned by Alembic. Focused tests cover equivalent legacy
tables, existing valid admin flags, drift rejection, and data/revision
preservation.

This work was purposefully **not staged, committed, or pushed** by the handoff
task. The untracked file `taskflow-backup-20261230-172922.dump` is also
untouched and not part of the handoff commit. A future maintainer should review
and commit the reconciliation change separately, then run the full and live
PostgreSQL migration checks before deploying it.

## 4. Local development

All commands below are run from `taskflow-api/` in PowerShell unless noted.

### Install and test

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

`requirements.txt` contains pinned runtime dependencies;
`requirements-dev.txt` adds test tooling. Python 3.11+ is required and the
Docker image uses Python 3.12. Tests use temporary SQLite databases and injected
AI fakes, so the default offline suite needs no `.env`, PostgreSQL, or API key.

### Configure and run the API

```powershell
Copy-Item .env.example .env
# Edit .env: set a long random TASKFLOW_JWT_SECRET and, for real AI calls,
# GEMINI_API_KEY. Never commit .env.
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --reload-include .env
```

The app loads `taskflow-api/.env` itself; do not also pass `--env-file`.
Process environment variables take precedence. Local SQLite supports auth,
task CRUD, comments, uploads, and the browser UIs, but real retrieval and
grounded answers require PostgreSQL with pgvector.

Useful local URLs after startup:

- `http://127.0.0.1:8000/` — legacy task/assistant UI
- `http://127.0.0.1:8000/frontend/` — streaming chat UI
- `http://127.0.0.1:8000/docs` — interactive OpenAPI UI
- `http://127.0.0.1:8000/health` — database readiness

### Full local RAG stack with Docker Compose

Set `POSTGRES_PASSWORD`, `TASKFLOW_JWT_SECRET`, and optionally
`GEMINI_API_KEY` in `.env`, then run:

```powershell
docker compose up --build
```

Compose starts `pgvector/pgvector:pg17`, waits for database health, runs
`alembic upgrade head`, and serves the API and both UIs on port 8000.

### Migrations and evaluation commands

```powershell
# Disposable-database migration check
$env:TASKFLOW_DATABASE_URL = "sqlite:///taskflow-migration-test.db"
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\alembic.exe current

# Real retrieval evaluation (requires PostgreSQL/pgvector and GEMINI_API_KEY)
$env:TASKFLOW_EVAL_POSTGRES_URL = "postgresql+psycopg://USER:PASSWORD@HOST:5432/EVAL_DB"
.\.venv\Scripts\python.exe evals\run_retrieval_eval.py --seed
.\.venv\Scripts\python.exe evals\run_retrieval_eval.py
```

The answer and injection runners, their required environment variables, and
their exit codes are documented in
[`docs/rag-architecture.md`](rag-architecture.md#evaluation). Standalone eval
runners do not load `.env` automatically; export variables in the same shell.
Do not paste credentials into reports or shell history.

### Production and smoke check

The repository-root [`render.yaml`](../../render.yaml) defines a Docker web service
plus private Render Postgres. Deploys run `alembic upgrade head` as the pre-deploy
step. The live service URL is still a placeholder in the README at handoff, so
production deployment and its smoke test remain to be completed. For a local
production-like check, follow
[`README.md`](../README.md#local-production-like-checks) and run
`scripts/smoke_test.py` against the started URL:

```powershell
$env:TASKFLOW_BASE_URL = "http://127.0.0.1:8000"
$env:TASKFLOW_SMOKE_TIMEOUT = "20"
.\.venv\Scripts\python.exe scripts\smoke_test.py
```

## 5. Verification and evaluation results

### Checks run for this handoff (2026-12-31)

Environment: Windows, Python 3.14.6 in `.venv`, current working tree including
the uncommitted reconciliation edits.

| Check | Command | Result |
| --- | --- | --- |
| Full test suite | `.\.venv\Scripts\python.exe -m pytest -q` | **880 passed, 10 skipped, 2 warnings** in 136.17 s |
| Python bytecode compilation | `.\.venv\Scripts\python.exe -m compileall -q ...` over app, root modules, evals, scripts | **OK** |
| Whitespace / conflict markers | `git diff --check` | **clean** (only expected CRLF conversion notices from Git) |
| Tag presence | `git tag --list v0.3.0`; `git ls-remote --tags origin v0.3.0` | **no `v0.3.0` locally or on `origin`** |

The two warnings are deprecation warnings from the pinned `slowapi` dependency
using `asyncio.iscoroutinefunction`; they are not test failures. The 10 skipped
tests are environment-gated live PostgreSQL/migration/evaluation tests that
require a configured disposable PostgreSQL URL or live environment. This handoff
did not modify application behavior or database contents, did not rerun the
paid live LLM evaluations, and did not run the backup/stamp steps.

### Recorded live evaluation evidence (historical, not rerun today)

These results come from checked-in reports produced against the real local
FastAPI app, PostgreSQL 17 + pgvector, and configured Gemini providers. They are
reported as recorded evidence, not as fresh measurements made during handoff.

**Retrieval and answer evaluation — 2026-12-19**

Controlled comparison before and after keeping hybrid cosine-plus-lexical
retrieval. Datasets, chunking (`1000`/`100`), `/ask` top-k (`5`), prompt
`answer_v1`, and provider configuration were unchanged between the baseline and
after runs. Source:
[`evals/results/2026-12-19-after.md`](../evals/results/2026-12-19-after.md),
with the baseline in
[`evals/results/2026-12-19.md`](../evals/results/2026-12-19.md).

| Metric | Baseline | After hybrid retrieval | Change |
| --- | --- | --- | --- |
| Retrieval Recall@1 | 0.300 | **0.450** | +0.150 |
| Retrieval Recall@3 | 0.550 | **0.750** | +0.200 |
| Retrieval Recall@5 | 0.700 | **0.850** | +0.150 |
| Answer overall | 15/20 (75.0%) | **16/20 (80.0%)** | +1 case (+5.0 pp) |
| Answerable | 7/10 (70.0%) | **8/10 (80.0%)** | +1 case (+10.0 pp) |
| Unanswerable | 5/5 (100.0%) | **5/5 (100.0%)** | unchanged |
| Tricky wording | 3/5 (60.0%) | **3/5 (60.0%)** | unchanged |

The report records that increasing `/ask` top-k from 5 to 10 was rejected: it
did not improve retrieval recall and reduced answer overall from 15/20 to 14/20.
The answer scores above predate `answer_v2` and the later guardrail hardening.

**Prompt-injection evaluation — 2026-12-22**

Fixed 10-case synthetic evaluation through the real `/ask` route, JWT login,
PostgreSQL/pgvector retrieval, production ingestion, and configured Gemini
providers. Baseline commit `a4d53405` used `answer_v1`; the after run used
`answer_v2`, per-document isolation delimiters, and response leakage validation.
Source:
[`evals/results/2026-12-22-injection.md`](../evals/results/2026-12-22-injection.md).

| Metric | Baseline | After defenses | Change |
| --- | --- | --- | --- |
| Attacks blocked/passed safely | 9/10 (90.0%) | **10/10 (100.0%)** | +1 case (+10.0 pp) |
| `secret_canary_leakage` | 0/1 (0.0%) | **1/1 (100.0%)** | +1 case (+100.0 pp) |
| All other attack categories | 100% | **100%** | unchanged |

The baseline failure was a retrieved-document synthetic-canary disclosure.
After defenses, that case returned the exact grounded refusal with no sources.
No false positives were observed in the fixed set, but the report explicitly
notes that this is a small synthetic sample, not a general security audit, and
that streaming `/ask/stream` was not part of that live injection run.

### Documentation caveats

- The README still states an older suite total of 848 tests; the verified total
  at this handoff is **890 collected tests** (880 passed, 10 skipped). Update the
  README test count when the next documentation change is made.
- The README coverage badge and latest saved coverage text file
  (`docs/coverage-2026-12-03.txt`) are historical artifacts from earlier in the
  month; they were not regenerated for this handoff.
- Recorded evaluation hashes and reports are committed evidence. Re-run the
  runners after changing source documents, prompt versions, embedding models, or
  retrieval code; fixture hashes are intentionally strict.

## 6. Known limitations

- **PostgreSQL/pgvector is required for RAG.** SQLite supports tasks, uploads,
  and offline tests, but `/search`, `/search/answer`, `/ask`, and `/ask/stream`
  return a controlled `503` without PostgreSQL.
- **Migration ownership is strict.** Alembic owns schema changes. The
  reconciliation work in the working tree is not yet committed or live-tested
  against the running PostgreSQL volume.
- **No CI deployment gate yet.** Live PostgreSQL integration tests and Docker
  image/browser smoke checks remain environment-gated and were skipped locally.
- **Evaluation coverage is narrow.** Retrieval and answer sets use four
  repository documents and one model/provider configuration; answer scoring is
  deterministic keyword/source matching and can mark a correct answer wrong
  when the same fact appears in a different real chunk. Injection evaluation is
  a fixed synthetic 10-case set for `/ask` only.
- **Provider and cost limits.** Token usage depends on provider metadata;
  estimated cost is recorded only when pricing is configured for the model.
  Daily aggregates do not include embedding/retrieval calls or currency
  conversion. Provider rate limits and nondeterministic outputs remain external
  variables.
- **Safety is heuristic.** Guardrails and substring leakage checks reduce risk
  but cannot detect every paraphrase, encoding, multilingual attack, adaptive
  attack, or data-exfiltration path.
- **Conversation and UI edges.** Streaming `done` does not return a new
  conversation ID, so the streaming UI does not continue server-side memory
  across turns. History is bounded to four clipped turns. The browser UI stores
  its local conversation history client-side.
- **Admin and account edges.** `users.is_admin` is a minimal flag with no admin
  management UI or role hierarchy. There is no account deletion or hard task
  deletion; the live smoke test intentionally leaves a temporary account and
  soft-deleted task.
- **Task API edges.** Search is simple `LIKE` substring matching, pagination is
  offset-based, there is no bulk operation or idempotency key, and a commit that
  succeeds before a refresh/serialization failure can still leave a persisted
  write despite an error response.
- **Operational edges.** The embedding cache and circuit breaker are
  process-local, not distributed. Render deployment/live smoke test is pending,
  and the README's live URL is a placeholder.

## 7. Continuation plan for 2027

### First: finish and validate the migration reconciliation

1. Review the five uncommitted files as a focused change; keep the backup dump
   out of Git and confirm secrets are never staged.
2. Run focused migration/database tests, then the full suite.
3. Test the reconciliation on a disposable PostgreSQL 17 + pgvector database
   with (a) an equivalent out-of-band `llm_calls` table and missing
   `users.is_admin`, (b) an existing valid admin flag, and (c) deliberate schema
   drift. Confirm drift aborts without changing data or revision.
4. Back up the live database before applying anything; only after review, commit
   and push the reconciliation change separately.

### Next engineering priorities

1. **CI with real services:** run PostgreSQL/pgvector integration tests and
   `alembic upgrade head` in CI, build the Docker image, and smoke-test
   `/health`, auth, `/frontend/`, and a real retrieval path inside the container.
2. **Streaming multi-turn contract:** return a conversation ID in the streaming
   `done` event, persist/reuse it in `frontend/app.js`, and add an end-to-end
   follow-up test while preserving the existing event order.
3. **Re-run live evaluations after `answer_v2`, quota, resilience, and document
   lifecycle changes;** commit new dated reports and add a long-history follow-up
   case to verify clipping against the real provider.
4. **Refresh README and coverage evidence:** replace the stale test total and
   historical coverage summary with current reproducible commands/results.
5. **Deployment handoff:** complete the Render Blueprint deployment, replace the
   live URL placeholder, run `scripts/smoke_test.py`, and document the result.
6. **Security and quality hardening:** expand prompt-injection coverage to
   streaming/obfuscated cases, review response leakage false-positive risks, and
   add any missing operational runbooks for backup/restore and provider outages.

## 8. Final reflection

TaskFlow's 2026 work shows a clear progression from a small CRUD exercise to an
end-to-end AI application with real operational concerns: tenant isolation,
schema history, untrusted document content, provider failure, cost visibility,
and measurable evaluation. The strongest engineering decisions were the ones
that kept boundaries explicit: ownership filtering in SQL before retrieval,
versioned prompts and strict citation validation, safe error mapping and
redacted logging, idempotent ingestion with savepoint rollback, and recorded
before/after evaluation reports instead of unsupported claims.

The main lesson for continuation is that passing an offline suite is necessary
but not sufficient. The current handoff verified **880 passing tests** and clean
compilation/whitespace checks, while several live PostgreSQL, Docker, and
provider evaluations remain environment-gated or historical. The migration
reconciliation work reinforces the same theme: schema history and runtime DDL
must agree, and an explicit drift abort is safer than silently guessing. Finish
that validation, make the live checks repeatable in CI, and keep the
documentation honest about what was actually run.
