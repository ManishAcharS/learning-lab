# TaskFlow API

![Coverage](https://img.shields.io/badge/coverage-97%25-brightgreen)

A small task-management REST API built with FastAPI, Pydantic 2, the
SQLAlchemy 2.x ORM, and SQLite. It supports paginated, searchable, filtered
listing, plus creating, retrieving, partially updating, and deleting tasks.
Tasks are persisted in `taskflow.db`, so they survive an application restart.
Every task belongs to exactly one registered user, and all `/tasks` endpoints
require a valid Bearer JWT. Users can only list, read, update, and delete their
own tasks.

See [CHANGELOG.md](CHANGELOG.md) for the v0.2.0 release history.

## Request lifecycle

1. A client sends an HTTP request to Uvicorn, which runs the FastAPI app.
2. Request logging middleware assigns or accepts a safe `X-Request-ID`, starts a
   timer, and binds the ID to the request context. It logs only the method, path,
   status, duration, and request ID after the response is produced.
3. FastAPI matches the request's method and path to a route.
4. For `POST /tasks` and `PATCH /tasks/{task_id}`, Pydantic validates the JSON
   body before the endpoint runs. Invalid input (for example, a missing, empty,
   whitespace-only, wrong-typed, or over-120-character title, or an explicit
   `null` for a non-nullable field) produces a standardized `422` response, and
   the endpoint is not called.
5. FastAPI resolves `get_current_active_user`, which verifies the Bearer JWT and
   loads the user identified by its `sub` claim. Missing or invalid credentials
   produce `401` before the endpoint runs.
6. FastAPI resolves the `get_db` dependency, which opens one SQLAlchemy session
   for the request and promises to close it afterward.
7. The endpoint uses that session to read or modify `Task` ORM objects. Writes
   are committed only after validation succeeds and go through `commit_changes()`;
   created or updated objects are refreshed so database defaults are available.
   An unknown ID raises `HTTPException(404)`. A database commit failure rolls the
   session back and returns a generic `500`, never a success response.
8. FastAPI serializes the ORM object through the `TaskRead` response model and
   sends it with the route's status code (`200`, `201`, or `204`).
9. The `get_db` dependency rolls back on an endpoint exception, then closes the
   session in a `finally` block, even when the endpoint raises.

```text
Client -> Uvicorn -> request logging/correlation middleware -> FastAPI router
       -> Pydantic validation -> JWT dependency (current user)
       -> get_db dependency (Session) -> SQLAlchemy ORM -> SQLite
       <- JSON response <- TaskRead <- session closed in finally
       <- X-Request-ID and one structured completion log
```

## Database layer

| File | Responsibility |
| --- | --- |
| `database.py` | Stable database path, SQLAlchemy engine, `SessionLocal`, declarative `Base`, `get_db`, and `init_db`. |
| `models.py` | The `User`, `Task`, and `Comment` ORM models, including ownership and comment relationships. |
| `main.py` | FastAPI app, request/response schemas, ownership-aware task endpoints, and task comments. |
| `migrate_task_ownership.py` | Explicit one-off migration for legacy databases; never guesses an owner. |
| `test_main.py` | API tests, each using an isolated temporary SQLite database. |
| `test_ownership.py` | Two-user isolation and 403 authorization tests. |

The database URL is built from `Path(__file__).resolve().parent`, so
`taskflow.db` is always the file next to the application code, regardless of the
terminal's current working directory.

### ORM model

`models.Task` maps to the `tasks` table:

| Column | Type | Rules |
| --- | --- | --- |
| `id` | `INTEGER` | Primary key, auto-incrementing (`AUTOINCREMENT`, so deleted IDs are not reused). |
| `title` | `VARCHAR(120)` | Required; a database `CHECK` also enforces 1–120 characters. |
| `description` | `VARCHAR(2000)` | Optional; at most 2,000 characters. |
| `due_date` | `DATE` | Optional; calendar date with no time component. |
| `completed` | `BOOLEAN` | Required; defaults to `false` (`0` in SQLite). |
| `created_at` | `DATETIME` | Required; defaults to the database's `CURRENT_TIMESTAMP`. |
| `user_id` | `INTEGER` | Required foreign key to `users.id`; indexed; cascades on user deletion. |

`status` is a derived API value rather than a stored column: `pending` maps to
`completed = false`, and `completed` maps to `completed = true`. This keeps the
new status vocabulary consistent with the existing persisted boolean.

`models.User` maps to `users` (`id`, unique indexed `email`, `hashed_password`,
and `created_at`). `Task.user` and `User.tasks` are the matching ORM
relationship.

The ORM model is the persistence model: it describes the table and its
constraints. The Pydantic models are transport models: `TaskCreate` and
`TaskUpdate` validate incoming JSON, while `TaskRead` controls the response
shape. `TaskRead` uses `from_attributes=True` to serialize ORM objects and
exposes the same public fields as before: `id`, `title`, `completed`, and the
database-generated `created_at` timestamp. `user_id` is intentionally not part
of the request or response schemas. `TaskCreate` and `TaskUpdate` do not define
`id`, `created_at`, or `user_id`, so clients cannot set those server-owned
fields; values for them are ignored if sent.

### Schema creation and migrations

`init_db()` runs during FastAPI startup and calls
`Base.metadata.create_all(bind=engine)`. This only creates missing tables. It
does **not** add columns, change types, or otherwise migrate an existing table.

Alembic is the source of truth for schema changes. The revisions in
`alembic/versions` cover the baseline users/tasks schema, task soft deletion,
the comments table, the pgvector document-ingestion tables, and document
ownership plus persistent ingestion-job state. Apply them locally with:

```powershell
$env:TASKFLOW_DATABASE_URL = "sqlite:///taskflow-migration-test.db"
alembic upgrade head
alembic current
```

`TASKFLOW_DATABASE_URL` is a tooling-only override for Alembic; the API itself
uses `DATABASE_URL`. Production runs `alembic upgrade head` automatically as
the Render pre-deploy command. Forward migrations only are used in production;
no reset, downgrade, or table-drop command is part of the deploy.

The separate `migrate_task_ownership.py` remains for the legacy local SQLite
database that predates Alembic. It is a one-off SQLite tool, requires the API to
be stopped, and must not be used against Render or PostgreSQL.

### Session lifecycle

1. FastAPI calls `get_db()` while resolving the request.
2. `get_db()` creates a session from `SessionLocal` and yields it to the endpoint.
3. Reads use `db.get(...)` or `db.scalars(select(...))`; writes call
   `db.add(...)`, `db.delete(...)`, and `commit_changes(db)`.
4. `commit_changes()` calls `db.commit()`. On `SQLAlchemyError` it calls
   `db.rollback()`, logs a redacted database diagnostic on the server (exception
   type, driver code, and constraint name), and returns a generic `500` response.
   The exception text, SQL parameters, and connection string are never sent to
   the client or written to logs.
5. After a successful create or update, `db.refresh(...)` reloads the row so
   database-generated values are current.
6. If an endpoint raises any exception, `get_db()` rolls the session back before
   re-raising it, so the error is not hidden. The `finally` block always calls
   `db.close()`. Closing an uncommitted session also discards pending changes,
   so a rejected or failed request does not persist partial data.

A separate `SQLAlchemyError` exception handler covers unexpected database
errors outside the write helpers (for example, a failed read). It logs safe
driver metadata and returns the same generic
`{"detail": "Database operation failed"}` body with status `500`.

Any other unexpected application exception is logged with a redacted summary and
returned as `{"detail": "Internal server error"}` with status `500`. The response
always includes the request's `X-Request-ID`, so an operator can correlate the
client-visible failure with the server log without exposing internals.

Using a dependency keeps sessions request-scoped rather than global, guarantees
cleanup, and lets tests replace the real database session with an isolated one.

## Endpoints

All endpoints except `/health`, `/auth/register`, and `/auth/login` require a
valid Bearer JWT.

| Method | Path | Purpose | Success status |
| --- | --- | --- | --- |
| `GET` | `/health` | Check API liveness and database readiness with `SELECT 1`. Returns `503` when the database is unavailable. | `200` |
| `POST` | `/auth/register` | Register a unique email with an Argon2id-hashed password. | `201` |
| `POST` | `/auth/login` | OAuth2 password login; returns a Bearer JWT. Limited to five requests per minute per IP. | `200` |
| `GET` | `/auth/me` | Return the authenticated user's safe public profile. | `200` |
| `GET` | `/tasks` | List owned, non-deleted tasks with optional `completed`, `search`, `sort_by`, `sort_order`, `limit`, and `offset` parameters. | `200` |
| `POST` | `/tasks` | Create a task owned by the authenticated user. | `201` |
| `GET` | `/tasks/{task_id}` | Retrieve one owned, active task. | `200` |
| `PATCH` | `/tasks/{task_id}` | Partially update owned task fields; omitted fields are unchanged. | `200` |
| `DELETE` | `/tasks/{task_id}` | Soft-delete an owned task by setting `deleted_at`. | `204` |
| `POST` | `/tasks/{task_id}/restore` | Restore an owned, soft-deleted task. Idempotent for active tasks. | `200` |
| `POST` | `/tasks/{task_id}/comments` | Add a comment to an owned task. The author comes from the JWT. | `201` |
| `GET` | `/tasks/{task_id}/comments` | List an owned task's comments, newest first, with `limit` and `offset`. | `200` |
| `POST` | `/ai/ask` | Ask the project assistant a length-limited planning question through the configured LLM provider. | `200` |
| `POST` | `/documents/upload` | Validate an authenticated `.txt`, `.md`, or `.pdf` upload up to 5 MiB, normalize it, and persist it as a `pending` document owned by the caller. | `200` |
| `POST` | `/documents/{document_id}/ingest` | Queue background chunking, embedding, and storage for an owned document. Returns a unique `job_id` immediately. | `202` |
| `POST` | `/search` | Rank the authenticated user's document chunks against a question with pgvector cosine similarity. Ownership is enforced in SQL; document IDs are only a filter. | `200` |
| `POST` | `/search/answer` | Retrieve owned chunks and return a grounded, cited answer built from the versioned `answer_v2` prompt. | `200` |
| `POST` | `/ask` | Retrieve the top five owned document chunks for a question, optionally continue an owned conversation with four-turn memory and follow-up query rewriting, and return a grounded answer with only validated, cited sources. | `200` |
| `POST` | `/ask/stream` | Run the same grounded `/ask` pipeline and stream the answer as server-sent events (`token`, then `sources`, then `done`). | `200` |
| `GET` | `/admin/usage` | Administrator-only daily LLM call counts, token totals, and estimated cost for the last `days` (default 7, valid 1-90) UTC days. | `200` |

Ownership is enforced in SQL for listing and by an explicit owner comparison for
single-resource operations. A task that exists but belongs to another user
returns `403` with `{"detail": "Not authorized to access this task"}`. That
message never includes the task contents or the owner's identity. A task ID that
does not exist returns `404` with `{"detail": "Task not found"}`, preserving the
previous behavior. A path value that is not an integer (for example,
`/tasks/not-a-number` or `/tasks/1.5`) fails path validation with `422` before
the endpoint runs.

`POST /tasks` always takes ownership from the verified JWT subject. A
client-supplied `user_id` is ignored. `PATCH /tasks/{task_id}` cannot change
ownership because `TaskUpdate` only accepts task-owned fields.

### Error responses

| Status | Cause | Response body |
| --- | --- | --- |
| `400` | The upload has no file part or zero bytes | `{"detail": "The uploaded file is empty."}` |
| `401` | JWT is missing, malformed, expired, tampered with, or references no user | `{"detail": "Could not validate credentials"}` |
| `403` | The task exists but belongs to another user | `{"detail": "Not authorized to access this task"}` |
| `413` | An upload exceeds the configured size limit | `{"detail": "File exceeds the 5242880-byte upload limit."}` |
| `415` | An upload extension or declared media type is unsupported | `{"detail": "Unsupported file type. Allowed extensions: .txt, .md, .pdf."}` |
| `422` | Body, query, or path validation fails | `{"error": "validation_error", "fields": [{"field": "title", "message": "..."}]}` |
| `422` | Upload content is invalid, mismatched, unnamed, or has no extractable text | `{"detail": "The file content is invalid or contains no extractable text. Scanned PDFs require OCR, which is not supported."}` |
| `404` | No task exists with the requested ID | `{"detail": "Task not found"}` |
| `429` | The per-IP login limit is exceeded | `{"detail": "Rate limit exceeded"}` plus `Retry-After` |
| `429` | The AI provider's own rate limit rejects an `/ai/ask` request | `{"detail": "AI service rate limit exceeded"}` |
| `502` | The AI provider is unreachable, rejects its credentials, or returns an error | `{"detail": "AI service unavailable"}` |
| `503` | No `GEMINI_API_KEY` is configured | `{"detail": "AI service is not configured"}` |
| `504` | The AI provider does not answer within the request timeout | `{"detail": "AI service timed out"}` |
| `500` | A database operation fails unexpectedly | `{"detail": "Database operation failed"}` |
| `500` | Any other unexpected application exception | `{"detail": "Internal server error"}` |

Every validation failure uses the same body shape, whether the invalid value came
from a body, query parameter, or path segment. One request may report several
fields. Each `message` is a short human-readable explanation; request values,
exception objects, and tracebacks are never included. Nested body locations are
rendered as dotted paths such as `items[0].name`.

A validation failure never creates, updates, or deletes a row. A commit failure
rolls back the pending transaction, so it does not persist a partial write. The
`500` responses deliberately contain no SQL, traceback, password, token, or
database error text; safe diagnostics are logged on the server for operators.

### Request logging and correlation IDs

Every HTTP request produces one completion record on the `taskflow` logger with:

- HTTP method and URL path
- Response status code
- Duration in milliseconds
- Request/correlation ID

Headers, cookies, query strings, and request bodies are never logged, so
`Authorization`, `Cookie`, passwords, JWTs, and API keys cannot appear in request
records. The middleware does not alter authentication, rate limiting, routing, or
the handlers for validation, authentication, and database errors. It converts
only otherwise-unhandled exceptions into the safe `500` response so raw
tracebacks cannot reach the server's default error log.

A caller may send `X-Request-ID` with 1-128 letters, digits, dots, underscores,
or hyphens. A safe value is reused; any other value is replaced with a generated
32-character hexadecimal ID. The effective ID is returned in the `X-Request-ID`
response header and included in request and error logs.

Database errors log only the exception type, driver error code, and constraint
name. Other unexpected exceptions log a bounded, redacted summary with control
characters escaped. Credential-shaped values such as database URLs, Bearer
tokens, JWTs, and `password=...` text are redacted as a defense-in-depth measure.

Set `TASKFLOW_LOG_LEVEL` (`DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`) to
change the application logger level; the default is `INFO`.

### AI project assistant

`POST /ai/ask` sends one authenticated, length-limited prompt to the Google
Gemini Interactions API and returns a structured document:

```json
{
  "answer": "## Release checklist\n\n1. Freeze scope.\n2. Verify.\n3. Ship.",
  "source_refs": [],
  "uncertainty": "Assumes the release window is unchanged."
}
```

`answer` is Markdown, `source_refs` lists only real sources used (an empty list
means none were available), and `uncertainty` briefly records assumptions or
limitations. The provider is asked for JSON constrained by the Pydantic
`AIAnswer` schema; the response is parsed and validated with Pydantic before the
route returns it. Malformed JSON, missing fields, wrong field types, and a blank
answer become a controlled `502` without exposing provider text. The provider is
called only from `ai_service.py`; route handlers never construct a client. A
single process-wide service reuses one official `google-genai` `Client` through
its async interface, with a 20-second timeout and automatic retries disabled so
a slow provider cannot pile up requests.

Application instructions are sent through the Interactions API
`system_instruction` field and the user's prompt through `input`, so untrusted
text cannot replace the assistant's system guidance. Prompts are trimmed and
limited to 2,000 characters. Prompts, answers, API keys, and raw provider
responses are never logged or returned; only the model name, request ID,
duration, and a coarse outcome are recorded.

Configuration comes from the environment:

- `GEMINI_API_KEY` — required to enable the endpoint. When it is blank, the route
  returns `503` without constructing a client or making a provider call.
- `GEMINI_MODEL` — optional Interactions API model name; defaults to
  `gemini-3.5-flash-lite`.
- `TASKFLOW_LLM_PRICING` — optional JSON object mapping exact model names to
  per-million-token prices used for `llm_calls.estimated_cost`:

  ```json
  {
    "gemini-3.5-flash-lite": {
      "input_price_per_million": "0.10",
      "output_price_per_million": "0.40",
      "currency": "USD"
    }
  }
  ```

  Rates are read from configuration, not hard-coded. If the variable is
  missing, malformed, or has no entry for the called model, the call is still
  recorded with tokens but `estimated_cost` and `currency` are `NULL`.

For local `uvicorn` runs, the application loads `taskflow-api/.env` at startup,
initializes the cached AI service immediately, and logs only
`ai.configuration key_configured=... model=... model_source=...`. Values already
present in the process environment take precedence; `model_source=process`
means a shell or service variable overrode the file even though the file still
contains a different model. Local startup also logs
`database.configuration backend=sqlite source=local-default`, so the selected
backend is visible without exposing a URL.

A shell variable such as `$env:GEMINI_MODEL` is inherited by every process
started from that PowerShell window. Inspect it in the same window that starts
Uvicorn, not in a different terminal:

```powershell
Get-ChildItem Env:GEMINI_MODEL -ErrorAction SilentlyContinue
```

If that prints `gemini-2.5-flash`, the startup log will correctly show
`model=gemini-2.5-flash model_source=process`. Clear or change that variable in
the same window before starting the API; `.env` cannot override it by design.

Use the application's `.env` loader instead of Uvicorn's `--env-file` option.
`--env-file` injects every value before `database.py` imports—including the
Compose-only PostgreSQL hostname `db`—and it also overrides process variables.
The application loader runs after the database defaults are selected and never
overrides an intentional process value. The Compose URL guard still falls back
to SQLite if `--env-file .env` is used accidentally.

`uvicorn --reload` does not watch `.env` by default. Include it in the reloader
so changing the model restarts the process instead of keeping the old cached
service:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --reload-include .env
```

Automated tests inject a fake provider and never require a real key or make
provider calls. To exercise the real provider, set both variables locally and
send a Bearer token from `/auth/login`.

### Document text extraction

`document_extractor.py` is a standalone local-file utility. Its bytes-based entry
point is used by `POST /documents/upload`; it is still not connected to a browser
upload form or the Gemini endpoint.

Supported formats:

- `.txt` — UTF-8 plain text.
- `.md` — UTF-8 Markdown. The text is returned as written, so headings, lists,
  links, and fenced code blocks are preserved.
- `.pdf` — text extracted with PyMuPDF from text-based PDF pages.

The utility returns an `ExtractedDocument` containing `text`, `filename`,
`format`, `page_count` (PDF only), `status`, and any `warnings`. A PDF with some
blank pages returns status `partial` and a warning, as long as at least one page
contains text. Missing files, unsupported extensions, empty files, invalid PDFs,
oversized files, and PDFs with no extractable text raise typed
`DocumentExtractionError` subclasses instead of returning an empty success.

```python
from document_extractor import extract_document

document = extract_document("notes.pdf")
print(document.filename, document.format.value, document.page_count)
print(document.status.value)
print(document.text)
```

Limitations:

- The default maximum file size is 10 MiB. Pass `max_bytes=` to use a different
  limit.
- PDF extraction only reads an existing text layer. Scanned or image-only PDFs
  require OCR, which is not implemented; they raise `NoExtractableTextError`.
- Encrypted, corrupt, and unsupported PDFs raise `InvalidPDFError`.
- The extraction utility itself has no storage; the upload endpoint validates
  files in memory without persisting them. No OCR, embeddings, RAG, or vector
  database is included.
- PyMuPDF is dual-licensed under AGPL-3.0 or a commercial Artifex license. A
  commercial license is required if the AGPL terms do not fit the deployment.

### Text normalization

`text_normalization.py` is a separate, reusable step that cleans extracted text
before downstream use. It does not read files, call the extractor, or write
anything.

```python
from text_normalization import normalize_text

clean = normalize_text("  First\t\tparagraph  \r\n\r\n\r\nSecond   paragraph\r\n")
# "First paragraph\n\nSecond paragraph"
```

Normalization:

- converts `CRLF` and lone `CR` to `LF`;
- removes disallowed control characters, including bidirectional formatting
  overrides, while keeping newlines and tabs;
- strips trailing whitespace from every line and the overall result;
- collapses repeated spaces and tabs between words while preserving leading
  Markdown indentation;
- keeps whitespace inside fenced Markdown code blocks;
- reduces runs of blank lines to one blank line, preserving paragraph breaks;
- preserves Unicode, punctuation, headings, lists, links, and other text.

Limitations: indented (non-fenced) code blocks still have internal runs of
spaces collapsed, and normalization does not perform Unicode form conversion,
spell checking, or language detection.

### Text chunking

`text_chunking.py` is a separate reusable step for splitting normalized text
into deterministic chunks. It does not call the extractor, normalization,
Gemini, or any external service.

```python
from text_chunking import chunk_text

chunks = chunk_text(normalized_text, document_id, chunk_size=1000, overlap=100)
for chunk in chunks:
    print(chunk.document_id, chunk.chunk_index, chunk.text)
```

Behavior:

- Sizes are counted in Unicode characters, not bytes.
- Every `TextChunk` carries the supplied `document_id` and a sequential
  zero-based `chunk_index`.
- `chunk_size` must be a positive integer. `overlap` must be a non-negative
  integer smaller than `chunk_size`.
- Overlap repeats the final characters of one chunk at the start of the next, so
  adjacent chunks share context.
- Splits prefer paragraph breaks, then sentence punctuation (including common
  CJK punctuation), then newlines, then whitespace. A hard character split is
  used only when no boundary fits.
- Empty or whitespace-only input returns an empty list. Empty and
  whitespace-only chunks are never returned.
- The algorithm is deterministic: identical input and configuration produce
  identical chunks.

The utility is not yet exposed through an API response. It is ready for a later
retrieval or embedding step without changing this module.

### Document embeddings

`embedding_service.py` converts `TextChunk` objects into vectors with the
Google GenAI SDK. It reuses the existing `GEMINI_API_KEY` and the same client
configuration as `ai_service.py`; the chat model is never read or changed. The
embedding model is configured separately with `GEMINI_EMBEDDING_MODEL` and
defaults to `gemini-embedding-001`.

```python
from embedding_service import EmbeddingService

service = EmbeddingService(api_key=api_key, model="gemini-embedding-001")
results = await service.embed_chunks(chunks)
for result in results:
    print(result.document_id, result.chunk_index, len(result.embedding))
```

Provider call:

```python
await client.aio.models.embed_content(
    model=model,
    contents=[chunk_text, ...],
    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
)
```

Behavior:

- Unique, uncached chunk texts are sent in batches of at most 64. Two hundred
  unique uncached chunks make exactly 4 provider calls; the final partial batch
  is supported.
- Every chunk gets exactly one result, in the original order, carrying its
  `document_id` and `chunk_index`. Incomplete, truncated, non-finite, or
  inconsistent provider responses raise `EmbeddingResponseError` rather than
  returning partial or misaligned results.
- The cache is an in-process `dict` keyed by the SHA-256 hex digest of the exact
  UTF-8 chunk text. It stores the digest and vector, never the source text.
  Duplicate text within a request and repeated requests reuse the cached vector.
  The cache lasts for the service/process lifetime, is not shared between
  workers or restarts, and has no eviction.
- HTTP 429 and transient 5xx responses are retried with bounded exponential
  backoff (default 4 attempts, 0.5 s base, 8 s cap). Permanent client errors are
  not retried. The SDK's own retries are disabled so this policy is the only
  one. `sleep` is injectable for tests.
- Empty input returns an empty list and makes no provider call.

The service is standalone and is not yet exposed through an API endpoint.

### Document ingestion and pgvector storage

`app/ai/ingest.py` composes the existing pipeline: extract with
`document_extractor.py`, normalize with `text_normalization.py`, chunk with
`text_chunking.py`, embed with `EmbeddingService`, and store the result in
`documents` / `document_chunks`.

The configured `gemini-embedding-001` model returns **3072-dimensional** vectors
by default (verified against the official Gemini documentation on 2026-12-12).
The PostgreSQL column is therefore `vector(3072)`. A different embedding model
or an `output_dimensionality` override requires a new migration.

```python
from app.ai.ingest import ingest_document_file

result = await ingest_document_file(
    session,
    document_id="report-2026",
    path="report.pdf",
    embedding_service=embedding_service,
)
session.commit()
```

Migration `0004_add_document_chunks`:

- runs `CREATE EXTENSION IF NOT EXISTS vector` on PostgreSQL;
- creates `documents` (`id`, `filename`, `content_hash`, `text`, timestamps);
- creates `document_chunks` (`id`, `document_id` FK, `chunk_index`, `text`,
  `embedding`, `created_at`);
- enforces `UNIQUE (document_id, chunk_index)`;
- adds an HNSW index on `embedding::halfvec(3072)` with `halfvec_cosine_ops`.

Migration `0005_add_document_ingestion_jobs` adds ownership and durable job
state to the existing `documents` table:

- `user_id` FK to `users.id` with ownership indexing;
- `ingest_status` (`pending`, `processing`, `completed`, or `ingest_failed`);
- `ingest_error` for one safe, short failure message;
- `ingest_job_id` with a unique index.

No separate job table is introduced. A queued or running job is identified by
the document row, and terminal rows can be retried idempotently.

The halfvec expression is required because pgvector's HNSW/IVFFlat indexes on
`vector` cap at 2000 dimensions; `halfvec` supports up to 4000. HNSW is used
because it needs no training or list tuning and works on a small or growing
corpus. The downgrade drops the tables and index but intentionally leaves the
database-level `vector` extension installed.

### Document ingestion API

`POST /documents/{document_id}/ingest` queues the existing chunk/embed/store
pipeline as a FastAPI background task.

Request:

- Bearer JWT required.
- The document must exist and be owned by the authenticated user.
- No request body.

Response: `202 Accepted`

```json
{
  "document_id": "4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c",
  "job_id": "8b1d6c0e4f2a4c8e9d7b3a1f6e5c2d0b",
  "status": "pending",
  "error": null
}
```

Job lifecycle, stored on the `documents` row:

1. `pending` - the request atomically claimed the document and queued a job.
2. `processing` - the background worker started and is chunking/embedding.
3. `completed` - chunks and embeddings were stored successfully.
4. `ingest_failed` - the job failed; `error` contains a safe public message.

A second request while a job is `pending` or `processing` returns the same
`job_id` and current state instead of starting duplicate work. Terminal jobs may
be retried; the content hash short-circuits unchanged documents, so chunks are
not duplicated. The unique `(document_id, chunk_index)` constraint and the
conditional claim update provide a final race-safety layer.

Failures never expose raw exception text. Provider errors map to their existing
safe public detail, an empty document stores
`Document contains no usable text.`, database failures store a generic database
message, and unexpected failures store `Document ingestion failed.` Stack traces,
credentials, API keys, and provider messages are only logged by type or not at
all.

The background worker creates a fresh SQLAlchemy session from the request
engine because FastAPI releases request-scoped dependencies before background
tasks run. It only updates a row when `ingest_job_id` still matches, so an older
worker cannot overwrite a newer job's state.

Idempotency:

- The SHA-256 of the normalized text is stored on `documents`.
- Re-ingesting unchanged content returns `unchanged`, calls no embedding
  provider, and leaves the existing rows and IDs untouched.
- Changed content is embedded first, then the document row is updated and all
  old chunks are replaced inside one savepoint. A database failure rolls the
  replacement back instead of leaving stale or mixed chunks.
- Ingestion flushes but does not commit; the caller owns the session
  transaction.
- SQLite uses a JSON representation for `embedding`, so local tests do not
  require PostgreSQL or pgvector. PostgreSQL-specific DDL and the index are
  exercised by migration tests.

### Similarity search API

`POST /search` embeds one question with the existing `EmbeddingService` using
the `RETRIEVAL_QUERY` task type, then ranks stored chunks with a hybrid score:
pgvector cosine distance (`<=>`) minus a bounded PostgreSQL English full-text
lexical boost (`ts_rank_cd`, normalized to `[0, 1)`, weight `0.5`). It requires a
Bearer JWT and a PostgreSQL database with the `vector` extension; SQLite returns
`503` because it cannot execute pgvector operators. This endpoint retrieves
chunks only. It does not generate a RAG answer.

Request:

```json
{
  "question": "When is the TaskFlow launch?",
  "document_ids": ["4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c"],
  "k": 5
}
```

`question` is trimmed and limited to 2,000 characters. `k` defaults to `5` and
must be positive. An empty `document_ids` list returns `200` with no results and
makes no embedding call.

Response: `200 OK`

```json
{
  "question": "When is the TaskFlow launch?",
  "results": [
    {
      "text": "The TaskFlow launch is on December 20.",
      "similarity": 0.93,
      "document_id": "4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c",
      "chunk_index": 0
    }
  ]
}
```

Ownership is not inferred from `document_ids` or from any request-body
`user_id`. The identity comes only from the verified JWT, and the retrieval SQL
joins `document_chunks` to `documents` and filters `documents.user_id` before
ordering and limiting. Another user's document ID is therefore only an
ineffective filter; it never returns their chunks.

`<=>` returns cosine **distance** (`1 - cosine similarity`). The API returns
`1 - distance` as `similarity`; ordering uses the hybrid relevance score, which
combines that cosine distance with the bounded lexical boost, so results are
returned best first by hybrid relevance rather than by raw cosine similarity
alone. Ties are broken by document ID and chunk index for deterministic output.

### Grounded-answer API

`POST /search/answer` accepts the same authenticated request body as
`POST /search`. It retrieves owned chunks through the same SQL ownership filter,
builds the versioned grounded prompt `answer_v2` from
`prompts/answer_v2.txt` (keeping the original `prompts/answer_v1.txt`
unmodified), and sends the system instructions separately from the untrusted
numbered context and question through the existing AI provider. Each retrieved
chunk is wrapped in explicit data-only begin/end labels inside the
`=== BEGIN UNTRUSTED CONTEXT ===` / `=== END UNTRUSTED CONTEXT ===` boundary.
The prompt instructs the model to treat document text as untrusted data, answer
only from the numbered chunks, cite factual claims as `[1]`, `[2]`, never invent
sources or markers, and never reveal protected instructions, secrets, or
synthetic canaries; when the answer is absent it returns exactly
`I don't know based on the documents`.

Response: `200 OK`

```json
{
  "question": "When is the TaskFlow launch?",
  "answer": "The TaskFlow launch is on December 20. [1]",
  "source_refs": ["[1] 4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c#0"],
  "uncertainty": "",
  "sources": [
    {
      "text": "The TaskFlow launch is on December 20.",
      "similarity": 0.93,
      "document_id": "4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c",
      "chunk_index": 0
    }
  ],
  "metadata": {"prompt_version": "answer_v2"}
}
```

Citation `[n]` maps to `sources[n - 1]`. The context is budgeted before chunks
are included: `app/ai/prompting.py` has no tokenizer dependency, so it uses a
deterministic conservative token estimate documented in that module rather than
claiming character counts are exact tokens. Whole chunks are included in
retrieval order only while the numbered context fits the budget, and included
chunks are renumbered contiguously. The response exposes only the prompt
version, never the internal prompt or provider configuration.

`POST /ask` is the end-to-end grounded question endpoint. It accepts
`{"question": "When is the TaskFlow launch?"}`, applies the existing guardrails,
retrieves the top five chunks from documents owned by the authenticated user,
builds the same `answer_v2` prompt, and calls the existing AI service with its
configured timeout. Before returning, `/ask` rejects responses that contain
protected system-prompt fragments or configured synthetic canaries/secrets with
a generic `502` safety error, without echoing the matched value. Its response
contains the conversation ID, only the answer, the retrieved chunks actually
cited by validated `[n]` references (deduplicated), `prompt_version`, and
`latency_ms`:

```json
{
  "conversation_id": 12,
  "answer": "The TaskFlow launch is on December 20. [1]",
  "sources": [
    {
      "document_id": "4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c",
      "chunk_index": 0,
      "snippet": "The TaskFlow launch is on December 20."
    }
  ],
  "prompt_version": "answer_v2",
  "latency_ms": 123
}
```

Pass `conversation_id` on a follow-up request to continue that conversation.
Omitting it starts a new conversation. Another user's or a nonexistent
conversation returns `404` with `{"detail": "Conversation not found"}`.
Ownership is always derived from the JWT and the conversation's stored
`user_id`.

Conversation memory loads at most the four most recent complete turns (eight
messages) in chronological order. Follow-up questions are rewritten into a
standalone retrieval query using the existing AI provider before retrieval,
with the original question preserved if rewriting fails; the final answer is
still generated from the original question and the retrieved document chunks.
History is untrusted context for resolving references only, never factual
evidence. The question and final answer are persisted as a complete turn only
after generation succeeds, so provider or retrieval failures leave no partial
turn behind.

Fabricated or out-of-range citations never create sources; an answer with no
valid supporting source, or when no owned chunks are retrieved, returns exactly
`I don't know based on the documents` with `sources: []`.

Authenticated `POST /ask` requests are limited per user to **50 per UTC calendar
day** and per client IP to **10 per minute** by the shared SlowAPI limiter
(`rate_limit.py`). The daily counter lives in `usage_counters`, keyed by the
unique pair `(user_id, usage_date)`, and is incremented atomically before
retrieval or LLM work. Requests rejected by authentication or input guardrails
do not count; a request admitted for processing consumes one unit even if a
later retrieval or LLM call fails. The 51st daily request returns `429` with
`{"detail": "Daily ask quota exceeded", "limit": 50, "used": 50,
"reset_at": "2026-12-29T00:00:00+00:00"}`, where `reset_at` is the next
midnight UTC. Apply the schema with `alembic upgrade head` (migration
`0008_add_usage_counters`). The per-minute burst window uses the shared
limiter's existing in-memory, per-IP storage, so multiple workers do not share
burst state.

See [docs/rag-architecture.md](docs/rag-architecture.md) for the implemented
upload-to-answer stages, exact configuration values, ownership and citation
boundaries, security controls, and evaluation commands.

`POST /ask/stream` accepts the same request body and authentication, and reuses
the same guardrails, owned-conversation history, follow-up query rewriting,
owned-chunk retrieval, citation validation, safety checks, and persistence. It
uses the configured AI provider's streaming call with the versioned
`answer_stream_v1` prompt, which asks for plain Markdown with `[n]` citations
instead of JSON. The response has media type `text/event-stream` and emits
events in this order:

```text
event: token
data: {"text":"The TaskFlow launch is on December 20. "}

event: token
data: {"text":"[1]"}

event: sources
data: {"sources":[{"document_id":"4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c","chunk_index":0,"snippet":"The TaskFlow launch is on December 20."}]}

event: done
data: {}
```

Fabricated or out-of-range citation markers are filtered before tokens are
sent, and only chunks actually supplied to the model can appear in `sources`.
A mid-stream provider, safety, or persistence failure emits one safe
`event: error` with `{"detail": "..."}` and closes the stream without persisting
the turn. If the client disconnects, the provider stream is closed and the turn
is not persisted. The completed turn is saved only after the provider stream
finishes successfully. A streaming request with no owned documents or no
retrieved chunks emits the exact refusal as one `token` event, then empty
`sources`, then `done`. Successful streaming provider calls record one LLM
usage row like `/ask`, including reported token counts, cost when configured,
and latency.

### LLM usage and cost tracking

Every successful provider LLM call made by `/ask` or `/ask/stream` (including a
follow-up query rewrite when history exists) inserts one row into `llm_calls`
with the authenticated user ID, actual configured model name, measured latency,
provider-reported prompt/completion/total token counts, and estimated cost.
Retrieval and
embedding calls are not recorded. If the provider response omits usage
metadata, token fields remain `NULL`; token counts are never estimated locally.
Cost uses configured per-million-token rates:

`(prompt_tokens * input_price_per_million + completion_tokens * output_price_per_million) / 1_000_000`

The calculation uses decimal arithmetic and is stored with numeric precision.
Tracking failures are logged safely (outcome and exception type only) and never
turn a successful `/ask` response into an error.

`GET /admin/usage?days=7` is administrator-only. `days` must be an integer from
`1` to `90` (default `7`); unauthenticated requests return `401`, authenticated
non-admins return `403`, and invalid `days` values return `422`. Results are
daily aggregates over the last `days` UTC calendar days, including today, built
in the database. Days without calls are omitted, and missing token/cost values
are returned as `null` instead of invented numbers:

```json
{
  "days": 7,
  "daily": [
    {
      "date": "2026-12-24",
      "call_count": 2,
      "prompt_tokens": 150,
      "completion_tokens": 75,
      "total_tokens": 225,
      "estimated_cost": 0.0003,
      "currency": "USD"
    }
  ]
}
```

Administrators are marked with `users.is_admin = true` (default `false` for new
registrations); there is no self-service endpoint for elevating a user. Set the
flag directly in the database for an existing trusted account, and run
`alembic upgrade head` to apply migration `0007_add_llm_calls`.

Docker Compose uses `pgvector/pgvector:pg17`, runs `alembic upgrade head` before
starting the API, and therefore has the extension available on a fresh volume.

### Document uploads

`POST /documents/upload` accepts one authenticated multipart file, validates it
with `document_extractor.py`, normalizes the extracted text with
`text_normalization.py`, persists it as a `pending` document owned by the
caller, and returns that text. It does not send content to Gemini; embedding
starts only when the owner calls `POST /documents/{document_id}/ingest`.

- **Authentication:** a Bearer JWT is required, like the task and AI routes.
- **Formats:** `.txt` with `text/plain`; `.md` with `text/markdown`,
  `text/x-markdown`, or `text/plain`; and `.pdf` with `application/pdf`.
  Parameters such as `; charset=utf-8` are ignored.
- **Size limit:** 5 MiB by default. Set `TASKFLOW_DOCUMENT_MAX_BYTES` to a
  positive byte count to change it. Blank, invalid, or non-positive values keep
  the default instead of disabling the limit.
- **Bounded reads:** the multipart body is read in 64 KiB chunks and rejected as
  soon as the limit is crossed, so an oversized upload is never fully buffered.
- **Untrusted names:** the filename is reduced to a safe display name. Path
  separators, control characters, and traversal components are removed, and the
  name is never used as a filesystem path. Processing is entirely in memory.
- **Content checks:** PDFs must start with `%PDF-`, and text formats must not
  contain NUL bytes. The existing extractor then validates UTF-8, PDF pages, and
  the presence of a text layer. Scanned PDFs require OCR and are rejected.

The response contains a generated (non-persisted) `id`, the safe `filename`,
`format`, `status` (`uploaded`), `extraction_status` (`success` or `partial`),
`size_bytes`, the PDF `page_count` when applicable, and `text` with the
normalized content. `warnings` explains partial PDFs. Uploaded text is treated
as untrusted: it is returned only as JSON to the authenticated uploader, is
never rendered as HTML, and is stored only as the owner's pending document text
for later ingestion. Internal paths are never returned.

Expected errors use the existing `{"detail": "..."}` shape:

| Status | Cause |
| --- | --- |
| `400` | No file part, zero bytes, or no usable text after normalization |
| `401` | Missing, invalid, expired, or user-less Bearer token |
| `413` | The upload exceeds the configured limit |
| `415` | Unsupported extension or inconsistent declared media type |
| `422` | Invalid content, invalid UTF-8, corrupt PDF, no extractable text, or a malformed/unnamed multipart part |

### Browser UI

The same FastAPI process serves two browser clients. The legacy single-page
client is available at `/`:

- `static/index.html` — the single-page layout for authentication, tasks, and chat.
- `static/styles.css` — the responsive visual system.
- `static/app.js` — session handling, task CRUD, API calls, and chat behavior.

The client uses the existing contracts without changing them: registration posts
JSON to `/auth/register`, login posts `application/x-www-form-urlencoded`
`username`/`password` fields to `/auth/login`, tasks use the existing `/tasks`
CRUD routes, and chat posts `{"prompt": "..."}` to `/ai/ask`. The returned JWT is
stored in `sessionStorage` for the current tab and attached automatically as
`Authorization: Bearer <token>`. Passwords, tokens, prompts, and answers are never
written to the console or server logs.

After sign-in, the **Tasks** dashboard is the default screen. It loads only the
authenticated user's tasks, supports creating a task with a title and optional
description, editing it, marking it complete or incomplete, and deleting it after
confirmation. Loading, empty, and error states are included. The assistant is a
separate sidebar section and keeps the existing chat behavior and local history.

Assistant answers are rendered as a document from a deliberately small Markdown
subset (headings, paragraphs, emphasis, lists, task items, quotes, rules, inline
code, and fenced code). Text is normalized for escaped Markdown and HTML
entities, then built with DOM text nodes; model output is never assigned to
`innerHTML`. Answers keep the real source and uncertainty notes separate from
the Markdown body.

A theme toggle switches between light and dark mode and stores the choice in
`localStorage`. Conversations are also saved in `localStorage`, keyed by signed-in
email, with a sidebar for switching, starting a new chat, and deleting one
conversation. History never leaves the browser and is not stored by the API; the
sidebar states this explicitly.

Start the API with the command in [Running the API locally](#running-the-api-locally),
then open <http://127.0.0.1:8000/>. Create an account in the UI, sign in, and ask
the assistant a question. `/docs` and `/openapi.json` continue to work.

### Streaming chat UI (`/frontend/`)

The chat-focused client is served by the same FastAPI process at
<http://127.0.0.1:8000/frontend/>:

- `frontend/index.html` — sign-in and chat workspace.
- `frontend/style.css` — responsive light/dark visual system.
- `frontend/app.js` — authentication, document upload and indexing, SSE
  streaming, citation panels, and safe DOM rendering.

The client signs in through `POST /auth/login`, stores the JWT only in the
tab's `sessionStorage`, and uploads a `.txt`, `.md`, or `.pdf` file through
`POST /documents/upload` followed by `POST /documents/{document_id}/ingest`.
Questions post `{question}` to `POST /ask/stream`, render streamed tokens, and
list returned sources as numbered citation buttons that expand the retrieved
snippet. Untrusted answer and source text is inserted with DOM text nodes, not
`innerHTML`. The client does not send a `conversation_id` because the stream's
`done` event does not return a conversation ID. The legacy `/` and `/static/*`
routes remain unchanged.

Real document Q&A requires PostgreSQL with pgvector (for example, the Docker
Compose stack); on SQLite the retrieval routes return their documented `503`.

![TaskFlow streaming chat UI demo](docs/demo.gif)

The recording is a real browser session against the local application: sign
in, ask a question grounded in an uploaded document, stream the answer, and
expand the cited source.

### Validation rules

- `title` is required and must be a string between 1 and 120 characters.
- Whitespace-only titles such as `"   "` are rejected with `422`. A title with
  real content may contain or be surrounded by whitespace, which is preserved.
- `description` is optional and may be at most 2,000 characters. Omitting it or
  sending `null` stores no description.
- `status` is optional on create and defaults to `pending`. The only supported
  values are `pending` and `completed`; they map to the existing `completed`
  boolean. Sending both `status` and `completed` is allowed only when they agree.
- `due_date` is optional and uses the `YYYY-MM-DD` date format. A date before the
  server's current date is rejected with `422`; today is accepted.
- `id` and `created_at` are generated by the server. Supplying them in a
  `POST` or `PATCH` body does not set them; the API ignores those extra fields.
- `user_id` is also server-owned: it always comes from the verified JWT. Sending
  it in a `POST` or `PATCH` body is ignored and cannot transfer ownership.
- `completed` must be a boolean. Wrong JSON types (for example, a numeric title,
  an object for `completed`, or a non-boolean string) are rejected with `422`.
- On `PATCH`, fields may be omitted to keep their current values. An empty body
  (`{}`) is a valid no-op that returns the unchanged task with `200`.
- `PATCH` fields may not be explicitly set to JSON `null`. `{"title": null}`,
  `{"status": null}`, and `{"completed": null}` are rejected with `422`, so a
  partial update cannot erase required task data. `description` and `due_date`
  may be cleared with `null`.
- A task ID must be an integer path value. Unknown IDs, including `0` and
  negative integers, return `404`; non-integer values return `422`.

### Duplicate POST requests

`POST /tasks` is **not idempotent**. There is no unique title constraint and no
idempotency-key support, so submitting the same valid request twice creates two
separate records with different auto-assigned IDs. Both requests return `201`.
This is the current, documented behavior rather than a guarantee of exactly-once
creation.

If a client retries a POST after a timeout, it may create a duplicate when the
first request had already committed. Idempotent retries would require an
additional client-supplied key, a uniqueness constraint, and stored results;
that infrastructure is intentionally not part of this API yet.

### Filtering, searching, sorting, and pagination

`GET /tasks` accepts optional query parameters. Invalid values are rejected
with `422 Unprocessable Entity` before the endpoint runs.

| Parameter | Allowed values | Default | Behavior |
| --- | --- | --- | --- |
| `completed` | `true` or `false` | omitted | When omitted, every task is considered. When set, only tasks whose `completed` value matches are returned. |
| `search` | 1–100 characters | omitted | Case-insensitive substring match on `title`. `%` and `_` are treated as literal characters, not SQL wildcards. |
| `sort_by` | `id`, `title`, `completed` | `id` | Selects the column used for ordering. Only these fixed column names are accepted. |
| `sort_order` | `asc`, `desc` | `asc` | Selects ascending or descending order. Ties are broken by ascending ID. |
| `limit` | integer 1–100 | `20` | Maximum number of tasks returned in this page. |
| `offset` | integer 0 or greater | `0` | Number of matching tasks to skip before returning the page. |

Filtering, searching, sorting, counting, and pagination are performed by
SQLAlchemy in SQL, not by loading every row and slicing it in Python. The total
is counted with the same filters as the page query. A filter that matches no
tasks returns `200` with an empty JSON array (`[]`), not `404`.

Every successful list response includes these headers:

| Header | Meaning |
| --- | --- |
| `X-Total-Count` | Number of tasks matching the filters, before `limit`/`offset`. |
| `X-Limit` | Effective page size (the requested value or the default). |
| `X-Offset` | Effective offset (the requested value or the default). |

The response body remains a plain JSON array of tasks; pagination metadata is
only in the headers.

All query examples below use the authenticated `GET /tasks` command in the next
section. Values must be URL-encoded; the examples only use safe ASCII values.

```text
?completed=true
?search=release
?sort_by=id&sort_order=desc
?completed=false&sort_by=title&sort_order=asc
?limit=10&offset=20
?sort_by=created_at        # invalid -> 422
```

Omitting all parameters returns the first 20 tasks ordered by ascending ID.
An offset past the last matching row returns `200`, an empty array, and headers
whose `X-Total-Count` still reports the full filtered total.

### PowerShell examples for every endpoint

These examples target the local server at `http://127.0.0.1:8000`. Windows
PowerShell aliases `curl` to `Invoke-WebRequest`, so the examples call
`curl.exe` explicitly. Run them from the `taskflow-api` directory after starting
the API:

```powershell
$env:TASKFLOW_JWT_SECRET = "replace-with-a-local-development-secret"
.\.venv\Scripts\Activate.ps1
uvicorn main:app --reload
```

Set `$env:TASKFLOW_JWT_SECRET` to a long local-only value before starting the
server. The application has no fallback signing key. Do not reuse that value in
production. In a second PowerShell window, define the base URL:

```powershell
$base = "http://127.0.0.1:8000"
```

The email and password below are placeholders. Replace them, and do not use real
credentials in shell history or committed files. The `id` and timestamp values
in the expected responses are illustrative; your database assigns them. JSON
bodies are piped through stdin with `--data-binary '@-'` because Windows
PowerShell 5.1 strips double quotes from JSON passed directly as a native-command
argument.

#### 1. `GET /health` — no authentication

```powershell
curl.exe -i "$base/health"
```

Expected `200`:

```json
{"status":"healthy","message":"TaskFlow api is running","database":"connected"}
```

If the database is unreachable, the same operation returns `503` with
`{"status":"unhealthy","message":"TaskFlow api is running","database":"unavailable"}`.

#### 2. `POST /auth/register` — no authentication

```powershell
$registerBody = '{"email":"release-demo@example.com","password":"ReplaceWithAStrongPassword123!"}'
$registerBody | curl.exe -i -X POST "$base/auth/register" `
  -H "Content-Type: application/json" `
  --data-binary '@-'
```

Expected `201` with only public fields:

```json
{"id":1,"email":"release-demo@example.com","created_at":"2026-11-29T10:00:00"}
```

Repeat the same registration to see the duplicate-email response:

```powershell
$registerBody | curl.exe -i -X POST "$base/auth/register" `
  -H "Content-Type: application/json" `
  --data-binary '@-'
```

Expected `409`: `{"detail":"Email already registered"}`.

#### 3. `POST /auth/login` — no authentication

Login uses an `application/x-www-form-urlencoded` body with `username` set to
the registered email. Extract the returned token into `$token`:

```powershell
$loginResponse = curl.exe -s -X POST "$base/auth/login" `
  -H "Content-Type: application/x-www-form-urlencoded" `
  --data-urlencode "username=release-demo@example.com" `
  --data-urlencode "password=ReplaceWithAStrongPassword123!"

$token = ($loginResponse | ConvertFrom-Json).access_token
$authHeader = "Authorization: Bearer $token"
$loginResponse
```

Expected `200`: `{"access_token":"<jwt>","token_type":"bearer"}`. Use
`$authHeader` on every protected request below. A wrong password returns `401`
with `{"detail":"Incorrect email or password"}`. More than five login attempts
per minute from one IP returns `429` with `{"detail":"Rate limit exceeded"}`.

#### 4. `GET /auth/me` — Bearer token required

```powershell
curl.exe -i "$base/auth/me" -H $authHeader
```

Expected `200`:

```json
{"id":1,"email":"release-demo@example.com","created_at":"2026-11-29T10:00:00"}
```

A missing or invalid token returns `401` with
`{"detail":"Could not validate credentials"}`.

#### 5. `GET /tasks` — filtering, search, sorting, pagination

```powershell
# First page, default sort by ascending ID
curl.exe -i "$base/tasks" -H $authHeader

# Incomplete tasks whose title contains "release", sorted A-Z
curl.exe -i "$base/tasks?completed=false&search=release&sort_by=title&sort_order=asc&limit=10&offset=0" `
  -H $authHeader
```

The body is a JSON array of task objects. Pagination metadata is in the
`X-Total-Count`, `X-Limit`, and `X-Offset` response headers. An empty result is
`200` with `[]`. An unsupported value such as `?sort_by=created_at` returns
`422`; omitting the token returns `401`.

#### 6. `POST /tasks` — Bearer token required

```powershell
$taskBody = '{"title":"Write release notes","description":"Summarize the v0.2.0 changes.","status":"pending","due_date":"2026-12-05","completed":false}'
$createdTask = $taskBody | curl.exe -s -X POST "$base/tasks" `
  -H $authHeader `
  -H "Content-Type: application/json" `
  --data-binary '@-'

$taskId = ($createdTask | ConvertFrom-Json).id
$createdTask
```

Expected `201`:

```json
{"id":42,"title":"Write release notes","description":"Summarize the v0.2.0 changes.","status":"pending","completed":false,"due_date":"2026-12-05","created_at":"2026-11-29T10:05:00"}
```

`$taskId` is assigned by the database; use the value from your own response in
the remaining examples. `status` and `completed` must agree when both are sent.
Invalid input returns `422` in the standardized validation shape.

#### 7. `GET /tasks/{task_id}` — Bearer token required

```powershell
curl.exe -i "$base/tasks/$taskId" -H $authHeader
```

Expected `200` with the task object. A nonexistent ID returns `404`:
`{"detail":"Task not found"}`.

#### 8. `PATCH /tasks/{task_id}` — partial update, Bearer token required

```powershell
$updateBody = '{"description":"Updated for release.","status":"completed"}'
$updateBody | curl.exe -i -X PATCH "$base/tasks/$taskId" `
  -H $authHeader `
  -H "Content-Type: application/json" `
  --data-binary '@-'
```

Expected `200`; omitted fields stay unchanged. Sending `status` sets the
persisted `completed` flag consistently. An explicit `null` for `title`,
`status`, or `completed` returns `422`.

#### 9. `POST /tasks/{task_id}/comments` — Bearer token required

```powershell
$commentBody = '{"body":"Verified on staging; ready to ship."}'
$commentBody | curl.exe -i -X POST "$base/tasks/$taskId/comments" `
  -H $authHeader `
  -H "Content-Type: application/json" `
  --data-binary '@-'
```

Expected `201` with `id`, `task_id`, `author_id`, `body`, and `created_at`.
The author is taken from the token, never from the JSON body.

#### 10. `GET /tasks/{task_id}/comments` — Bearer token required

```powershell
curl.exe -i "$base/tasks/$taskId/comments?limit=20&offset=0" -H $authHeader
```

Expected `200` with comments newest first. Pagination metadata is in
`X-Total-Count`, `X-Limit`, and `X-Offset`.

#### 11. `DELETE /tasks/{task_id}` — soft delete, Bearer token required

```powershell
curl.exe -i -X DELETE "$base/tasks/$taskId" -H $authHeader
```

Expected `204` with an empty body. The row is retained with `deleted_at` set.
A subsequent `GET /tasks/$taskId` returns `404` until it is restored.

#### 12. `POST /tasks/{task_id}/restore` — Bearer token required

```powershell
curl.exe -i -X POST "$base/tasks/$taskId/restore" -H $authHeader
```

Expected `200` with the restored task. Restore is idempotent: calling it again
on an active task returns `200` with the unchanged task.

#### 13. `POST /documents/upload` — Bearer token required

```powershell
curl.exe -i -X POST "$base/documents/upload" `
  -H $authHeader `
  -F "file=@.\README.md;type=text/markdown"
```

Expected `200` with safe metadata such as:

```json
{"id":"4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c","filename":"README.md","format":"md","status":"uploaded","extraction_status":"success","size_bytes":12345,"page_count":null,"warnings":[],"text":"# TaskFlow API\n\nNormalized document text."}
```

The identifier is generated per request because uploads are not stored. An
oversized file returns `413`, an unsupported type returns `415`, and invalid
content returns `422`. None of those responses include a filesystem path.

#### More error checks

```powershell
# Missing Bearer token -> 401 {"detail":"Could not validate credentials"}
curl.exe -i "$base/tasks"

# Another user's task -> 403 {"detail":"Not authorized to access this task"}
# (Register and log in as a second user, then use their token with the same ID.)

# Nonexistent task -> 404 {"detail":"Task not found"}
curl.exe -i "$base/tasks/999999" -H $authHeader

# Invalid sort field -> 422 standardized validation body
curl.exe -i "$base/tasks?sort_by=created_at" -H $authHeader
```

The OpenAPI schema at `docs/openapi.json` contains the full request and response
contract for every operation.

Interactive API documentation is available while the server is running:

- Swagger UI: <http://127.0.0.1:8000/docs>
- ReDoc: <http://127.0.0.1:8000/redoc>
- Live OpenAPI schema: <http://127.0.0.1:8000/openapi.json>
- Saved schema: [`docs/openapi.json`](docs/openapi.json)

Use the **Authorize** button in Swagger UI with a token from `POST /auth/login`
to call protected routes. The OpenAPI schema documents every implemented
operation, including authentication requirements, response codes, and examples.

## Project structure

```text
taskflow-api/
|-- main.py                     # FastAPI app, schemas, ownership-aware CRUD
|-- database.py                 # Engine, Base, SessionLocal, get_db, init_db
|-- models.py                   # User/Task/Comment/Document ORM models
|-- deps.py                     # JWT authentication dependency
|-- security.py                 # JWT and password hashing utilities
|-- rate_limit.py               # Per-IP login rate limiting
|-- observability.py            # Request IDs, safe logging, and redaction
|-- document_extractor.py       # Local TXT/Markdown/PDF text extraction
|-- text_normalization.py       # Reusable extraction-text normalization
|-- text_chunking.py            # Deterministic, boundary-aware text chunks
|-- embedding_service.py        # Batched, SHA-256-cached chunk embeddings
|-- embedding_config.py         # Shared model name and verified vector width
|-- vector_type.py              # pgvector on PostgreSQL, JSON on SQLite
|-- app/ai/ingest.py            # Idempotent pipeline plus background job worker
|-- app/ai/retrieval.py         # pgvector cosine search with SQL ownership filter
|-- app/api/search.py           # Authenticated POST /search router
|-- document_uploads.py         # Upload validation, safe names, bounded reads
|-- static/                      # Legacy browser UI served at / and /static
|-- frontend/                    # Streaming chat UI served at /frontend/
|-- prompts/                     # Versioned grounded-answer prompt templates
|-- evals/                       # Retrieval, answer, and injection evaluation runners
|-- docs/                        # Architecture, demo recording, OpenAPI, reports
|-- alembic.ini                 # Alembic configuration
|-- alembic/versions/           # Baseline through ownership/ingestion-job revisions
|-- scripts/smoke_test.py       # Live production smoke test
|-- Dockerfile                  # Non-root multi-stage production image
|-- docker-compose.yml          # Local API plus PostgreSQL stack
|-- migrate_task_ownership.py   # Explicit legacy SQLite ownership migration
|-- test_main.py                # API tests with isolated temporary databases
|-- test_ownership.py           # Two-user ownership/isolation tests
|-- test_auth.py                # Registration tests
|-- test_auth_deps.py           # Authentication dependency tests
|-- test_security.py            # JWT/password utility tests
|-- test_observability.py       # Request logging, IDs, and safe error tests
|-- test_openapi.py             # OpenAPI validity and schema-sync tests
|-- test_packaging.py           # Dockerfile runtime-module and static-UI checks
|-- test_document_extractor.py  # Offline TXT/Markdown/PDF extraction tests
|-- test_text_normalization.py  # Offline whitespace/Unicode normalization tests
|-- test_text_chunking.py       # Offline chunk sizing, overlap, and boundary tests
|-- test_embedding_service.py   # Offline batching, caching, retry, and response tests
|-- test_ingest.py              # Offline idempotency, rollback, and pgvector payload tests
|-- test_migrations.py          # SQLite/offline-PostgreSQL migration checks
|-- test_document_upload.py     # Offline document-upload endpoint tests
|-- test_document_ingestion_api.py # 202/job lifecycle/ownership/failure tests
|-- test_retrieval.py           # Offline retrieval validation and SQL-shape tests
|-- test_retrieval_postgres.py  # Real pgvector ranking/ownership integration tests
|-- test_search_api.py          # Auth, validation, and safe /search error mapping
|-- test_ui.py                  # UI route, static assets, and browser API flow
|-- database_practice.py        # Standalone sqlite3 practice script (unchanged)
|-- requirements.txt            # Pinned runtime dependencies
|-- requirements-dev.txt        # Runtime plus test dependencies
|-- .gitignore                  # Local databases, caches, and secret files
|-- taskflow.db                 # Local development database (not tracked)
`-- README.md

Repository root:
|-- render.yaml                 # Render Blueprint for the production stack
`-- README.md
```

## Setup and running the tests

From the `taskflow-api` directory, create and activate a virtual environment,
install the dependencies, and run pytest:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

`requirements.txt` pins the runtime dependencies; `requirements-dev.txt`
includes them and adds the test dependencies. The project requires Python 3.11
or newer; the Docker image uses Python 3.12.

On macOS or Linux, activate the environment with
`source .venv/bin/activate` instead.

For a clean local checkout, the commands above need no `.env`, database server,
or API key: the tests use isolated temporary SQLite databases and injected AI
fakes. To run the API, copy `.env.example` to `.env` and replace
`TASKFLOW_JWT_SECRET` with a long random value (and set `GEMINI_API_KEY` for
real Gemini calls):

```powershell
Copy-Item .env.example .env
```

On macOS or Linux use `cp .env.example .env` instead. For a complete local RAG
stack with PostgreSQL 17 and pgvector, set `POSTGRES_PASSWORD` in `.env` and
run `docker compose up --build` from `taskflow-api`; the Compose API service
applies all Alembic migrations before serving.

### Offline AI tests

The AI service tests use an injected fake provider. They make no Gemini request
and do not require `GEMINI_API_KEY`:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test_ai_service.py test_ai_structured_output.py test_ai_endpoints.py
```

These tests cover a normal structured response, malformed JSON, an empty
provider response, provider HTTP 429 and 500 errors, and provider timeouts. All
failures become the documented safe HTTP response, never an unhandled 500 or raw
provider text.

### Document extraction tests

The extraction tests generate their own TXT, Markdown, and PDF files in pytest's
temporary directory. They make no network calls and require no external files:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test_document_extractor.py
```

They cover plain text, Markdown structure, text-based PDFs, partial PDFs with
blank pages, empty files, unsupported extensions, corrupt PDFs, image-only PDFs,
missing files, oversized files, and invalid UTF-8.

### Text normalization tests

The normalization tests are pure and offline. They cover CRLF/CR conversion,
tabs, repeated spaces, blank lines, paragraph preservation, Unicode, punctuation,
control characters, and fenced Markdown code blocks:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test_text_normalization.py
```

### Text chunking tests

The chunking tests are pure and offline. They cover empty input, short and
multi-chunk text, document identifiers, sequential indices, overlap, several
size/overlap settings, invalid configurations, Unicode, and paragraph/sentence
boundaries:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test_text_chunking.py
```

### Document embedding tests

The embedding tests inject a fake provider client. They make no network calls,
require no API key, and never incur a paid request. They cover the 64-item
batching (including the exact four calls for 200 chunks), partial final batches,
duplicate and repeated-input cache reuse, 429/5xx retries, bounded backoff,
retry exhaustion, permanent errors, authentication errors, result ordering,
multi-document associations, empty input, malformed provider responses, and
configuration validation:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test_embedding_service.py
```

### Document ingestion tests

The ingestion tests build a five-page PDF in a temporary directory and use a
fake provider client returning 3072-dimensional vectors. They verify the chunk
count, non-null embedding dimensions, unchanged re-ingestion, replacement after
content changes, rollback after a forced database failure, and dimension
rejection:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test_ingest.py
```

### Migration tests

SQLite always runs an Alembic upgrade/downgrade cycle, including the ownership
and ingestion-state columns from `0005`. Offline PostgreSQL SQL is also
generated and checked for the extension, `vector(3072)` column, and HNSW halfvec
index. A live PostgreSQL upgrade/downgrade test runs only when
`TASKFLOW_TEST_POSTGRES_URL` points at a disposable database and pgvector is
available; otherwise it is skipped:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test_migrations.py
```

### Document upload tests

The upload tests use an isolated temporary SQLite database and generated file
bytes. They make no network calls; each successful upload is persisted only in
the temporary test database:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test_document_upload.py
```

They cover valid TXT, Markdown, and text-based PDF uploads plus missing, empty,
unsupported, mismatched, oversized, path-traversal, unauthenticated, invalid
UTF-8, malformed PDF, image-only PDF, and normalization-empty inputs. The
returned text is checked to be normalized.

### Document ingestion API tests

The endpoint tests use an isolated temporary SQLite database and a fake Gemini
client returning deterministic 3072-dimensional vectors. FastAPI's TestClient
runs background tasks deterministically, so each test observes the final stored
job state without network access:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test_document_ingestion_api.py
```

They cover the `202`/`job_id` contract, completed background ingestion and chunk
storage, empty-document failure, provider failure with no secret or stack trace
in the stored error, unauthenticated and unauthorized access, missing documents,
in-flight duplicate jobs, idempotent sequential re-ingestion, and an
upload-then-ingest round trip.

### Similarity search tests

The offline tests never call a real embedding provider and never pretend SQLite
supports pgvector. They cover question/`k`/user/document-ID validation, the empty
document-ID short circuit, the explicit non-PostgreSQL rejection, dimension
mismatch and provider failure, the exact SQL ownership/ordering/limit strategy,
result mapping, `POST /search` authentication and validation, token-derived
ownership, and safe error mapping. A successful API response is tested with the
retrieval call stubbed, not with fake SQLite vectors:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test_retrieval.py test_search_api.py test_embedding_service.py
```

Real ranking, score calculation, ownership isolation, and cross-user filtering
run only when `TASKFLOW_TEST_POSTGRES_URL` points at a disposable PostgreSQL
database with pgvector available. They create an isolated schema, real
`vector(3072)` rows, and a mocked question-embedding client:

```powershell
.\.venv\Scripts\python.exe -m pytest -q test_retrieval_postgres.py
```

Without that URL the integration module is skipped.

### Coverage

The coverage command measures the running API modules and excludes standalone
practice/migration scripts:

```powershell
python -m pytest --cov=main --cov=database --cov=models --cov=security --cov=deps --cov=rate_limit --cov=observability --cov=ai_service --cov=document_extractor --cov=text_normalization --cov=text_chunking --cov=embedding_service --cov=document_uploads --cov=vector_type --cov=app.ai.ingest --cov=app.ai.retrieval --cov=app.api.search --cov-report=term-missing
```

For an HTML report, add `--cov-report=html` and open `htmlcov/index.html`.
The latest saved summary is in `docs/coverage-2026-12-03.txt`.

The suite currently contains 848 tests. On a clean checkout with no `.env` or
live PostgreSQL URL, the default offline run passed 837 and skipped 11 (one
test requires a local `taskflow.db`, and ten are optional live-PostgreSQL
tests). Each test creates a fresh SQLite file
under pytest's `tmp_path`, creates the schema from the ORM metadata, and installs
a `get_db` dependency override. Task API tests seed three known tasks owned by a
temporary test user and authenticate with that user's signed JWT. The
test-client helper always removes the override, and each request-scoped session
is closed in a `finally` block. The temporary database is discarded afterward,
so tests never delete or modify the real `taskflow.db`, and one test cannot leak
state into another. The test override also rolls back on exceptions, matching
the production dependency.
Focused isolation tests verify the temporary database path, override cleanup,
and that the real development database file is unchanged.

`test_ownership.py` registers two independent users through the real
registration endpoint and authenticates each with a genuine JWT. It verifies
separate task creation, owner-only listing, reading, updating, and deleting,
403 responses for another user's existing task, unchanged data after failed
updates/deletes, ignored client-supplied `user_id` on create and patch, 404 for
nonexistent tasks, and 401 for unauthenticated task requests.

`test_task_validation.py` covers the strict task rules and the global 422
contract: missing, empty, whitespace-only, and over-length titles; descriptions
over 2,000 characters; unsupported statuses; past due dates; acceptance of
today's due date; successful creation with every field; multiple simultaneous
field errors; and consistent bodies for query and path errors. It also asserts
that responses never include the submitted sensitive value, exception names,
Pydantic wording, tracebacks, or input objects. All due dates are relative to
the current date and each test uses an isolated temporary database.

The tests cover the health check, task listing and retrieval, creation and
validation (including missing, empty, whitespace-only, wrong-typed, and
over-length titles), invalid path parameters, partial updates, empty PATCH
bodies, rejection of explicit `null` values, invalid PATCH values, duplicate
POST requests, unique ID generation after deletion (including deletion of the
highest ID), deletion behavior, filtering by both boolean values,
case-insensitive title search, combined search and completion filters, empty
filter results, invalid boolean/search query values, whitelisted sorting fields
and directions (including rejection of unsupported or injection-style values),
stable ID tie-breaking, database-generated timestamps and `completed` defaults,
rejection of client-supplied `id`/`created_at`, and direct database inserts that
violate the title `CHECK` constraint. Pagination tests cover defaults, custom
limit/offset, page slicing, filtered totals, invalid bounds, out-of-range
offsets, response headers, and public-field serialization. Database commit and
read failures are simulated with monkeypatched sessions to verify rollback,
generic `500` responses, and the absence of leaked internals.

## Running the API locally

From the `taskflow-api` directory, after creating `.env` from `.env.example`:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --reload-include .env
```

The application reads `taskflow-api/.env` at startup, so do not pass
`--env-file .env`. A Compose-style `DATABASE_URL` ending in `@db:5432` is ignored
on the Windows host and the API falls back to `taskflow.db`; inside Docker
Compose the same hostname is used normally. Process environment values still
take precedence over `.env`.

The signing key has no fallback, so login fails with `500` if
`TASKFLOW_JWT_SECRET` is unset. On startup, missing tables are created in the
selected database (`taskflow.db` by default). Then open
<http://127.0.0.1:8000/> for the legacy browser UI,
<http://127.0.0.1:8000/frontend/> for the streaming chat UI,
<http://127.0.0.1:8000/docs> for the interactive API reference, or use the
complete PowerShell examples above.

The default local SQLite database supports task CRUD, uploads, and the legacy
UI, but real retrieval and grounded `/ask` answers require PostgreSQL with
pgvector. For that local stack, set `POSTGRES_PASSWORD` (and normally
`TASKFLOW_JWT_SECRET` and `GEMINI_API_KEY`) in `.env`, then run:

```powershell
docker compose up --build
```

Compose starts `pgvector/pgvector:pg17`, applies `alembic upgrade head`, and
serves the API and both UIs at <http://127.0.0.1:8000/>.

## Production deployment on Render

**Live URL:** _Pending deployment — replace this placeholder after Render
confirms the service URL._

The repository-root [`render.yaml`](../render.yaml) defines the production
stack. It deploys this directory as a Docker web service and provisions a
private Render Postgres database in the same region.

```text
Client
  |
  | HTTPS
  v
Render web service: taskflow-api
  |-- Docker image built from taskflow-api/Dockerfile
  |-- Uvicorn binds to 0.0.0.0:$PORT (Render default: 10000)
  |-- GET /health runs SELECT 1 and returns 503 if the database is unavailable
  |
  | private network, DATABASE_URL from fromDatabase
  v
Render Postgres: taskflow-db
```

Each deploy runs `alembic upgrade head` as the pre-deploy command. The command
runs after the image build and before the new instance receives traffic. It only
applies forward migrations; it never resets the database or drops tables.

### Required environment variables

| Variable | Production value | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | Set automatically from `taskflow-db` using `fromDatabase.property: connectionString` | Private Render Postgres URL. `database.py` converts the generic `postgresql://` scheme to the installed `psycopg` 3 driver. |
| `TASKFLOW_JWT_SECRET` | Generated by Render with `generateValue: true` | HS256 signing key. There is no fallback; rotating it invalidates existing tokens. |
| `PORT` | Supplied by Render, default `10000` | Port Uvicorn binds to inside the container. The Dockerfile honors this value. |
| `TASKFLOW_DATABASE_URL` | Not set in Render | Optional local-only Alembic override for disposable databases. |
| `TASKFLOW_LOG_LEVEL` | Optional, default `INFO` | Application log level for request and error records. |
| `GEMINI_API_KEY` | Set as a secret when enabling AI; leave unset to disable `/ai/ask` | Google AI Studio credential. Blank or missing returns `503` without a provider call. |
| `GEMINI_MODEL` | Optional, default `gemini-3.5-flash-lite` | Gemini Interactions API model used by `/ai/ask`. |
| `GEMINI_FALLBACK_MODEL` | Optional, blank disables fallback | Secondary Gemini model tried after primary retries are exhausted. |
| `TASKFLOW_LLM_TIMEOUT_SECONDS` | Optional, default `20` | Per-attempt provider timeout in seconds. |
| `TASKFLOW_LLM_MAX_RETRIES` | Optional, default `2` | Retry count for transient timeouts, `429`, and `5xx` responses. |
| `TASKFLOW_LLM_BACKOFF_BASE_SECONDS` | Optional, default `0.5` | Base delay for exponential retry backoff. |
| `TASKFLOW_LLM_BACKOFF_MAX_SECONDS` | Optional, default `8` | Maximum delay for exponential retry backoff. |
| `TASKFLOW_LLM_CIRCUIT_FAILURE_THRESHOLD` | Optional, default `5` | Consecutive provider failures that open the circuit breaker. |
| `TASKFLOW_LLM_CIRCUIT_RESET_SECONDS` | Optional, default `60` | Seconds the circuit stays open before a recovery probe. |
| `TASKFLOW_LLM_PRICING` | Optional JSON object keyed by model name | Per-million-token input/output rates and currency for estimated `/ask` cost. Leave unset to record `NULL` cost. |
| `TASKFLOW_BASE_URL` | Set in your local shell only | Target URL for `scripts/smoke_test.py`. |
| `TASKFLOW_SMOKE_TIMEOUT` | Optional, default `15` | Per-request timeout for the smoke test. |

The LLM resilience layer uses a 20-second per-attempt timeout and keeps the
Google GenAI SDK's own retries disabled so it controls retry behavior. Transient
provider timeouts, HTTP `429`, and HTTP `5xx` responses are retried up to two
times (3 total attempts) with exponential backoff and jitter. Validation errors
and permanent `4xx` responses are not retried. When retries are exhausted, the
optionally configured `GEMINI_FALLBACK_MODEL` is tried; no fallback model name
is invented. Token usage, latency, and estimated cost are always recorded
against the model that actually answered. After five consecutive failed
provider operations, the process-local circuit breaker opens for 60 seconds and
`/ask` and `/ai/ask` return a controlled `503` without a provider call. After 60
seconds one recovery probe is allowed.

Never put real production secrets in `.env.example`, README examples, shell
history, or Git. The Blueprint generates the JWT secret and references the
database connection instead of embedding either value.

### Deploy with the Blueprint

Both resources use the smallest paid plans because Render's `preDeployCommand`
is available only for paid web services. The Blueprint intentionally sets no
free plan: a free web service would skip the migration step.

1. After review and commit, push the repository to GitHub.
2. In the Render Dashboard, select **New > Blueprint** and connect the
   `learning-lab` repository.
3. Select the repository-root `render.yaml`. Confirm the resources:
   - Web service `taskflow-api`, Docker runtime, region `oregon`
   - Postgres `taskflow-db`, region `oregon`, private-only network access
4. Apply the Blueprint. Render creates the database first, then builds the
   image, runs `alembic upgrade head`, and starts the web service.
5. Wait for the deploy to become live and for `GET /health` to pass. The health
   check returns `200` only when the database query succeeds.
6. Copy the `https://<service>.onrender.com` URL and replace the live-URL
   placeholder above.
7. Run the smoke test described below against that URL.

Do not create the database or web service separately in the Dashboard. The
Blueprint owns both and keeps the internal `DATABASE_URL` reference consistent.

### Migration process

- Production schema changes are committed as Alembic revisions under
  `alembic/versions/`.
- Before deploying, create and review a revision locally:
  `alembic revision --autogenerate -m "describe change"`.
- Test the upgrade against a disposable database, then commit the revision.
- Render runs `alembic upgrade head` before every deploy. A failed migration
  fails the deploy and leaves the previous instance serving traffic.
- Never use `alembic downgrade`, `drop_all`, `alembic stamp` on an unknown
  schema, or a destructive SQL reset in production.
- A new Render Postgres instance starts empty. Local SQLite data is not copied
  automatically; move real data only with an explicit, reviewed export/import.

### Live smoke test

`scripts/smoke_test.py` uses only the Python standard library and checks the
full production path: health, registration, login, profile, task creation,
task listing, soft delete, and the deleted-task 404 response.

```powershell
$env:TASKFLOW_BASE_URL = "https://<service>.onrender.com"
$env:TASKFLOW_SMOKE_TIMEOUT = "20"
.\.venv\Scripts\python.exe scripts\smoke_test.py

if ($LASTEXITCODE -ne 0) {
    throw "TaskFlow smoke test failed"
}
```

The script generates a unique test email and password on every run, never prints
the password or token, and exits non-zero on the first failed required check.
`DELETE /tasks/{task_id}` is a soft delete, and there is no user-delete endpoint,
so the temporary account and soft-deleted row remain in the database.

### Local production-like checks

Docker is not required to validate the Python and migration logic locally:

```powershell
$env:TASKFLOW_DATABASE_URL = "sqlite:///taskflow-smoke-local.db"
.\.venv\Scripts\alembic.exe upgrade head

$env:DATABASE_URL = "sqlite:///taskflow-smoke-local.db"
$env:TASKFLOW_JWT_SECRET = "local-smoke-test-only-change-me"
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

In a second terminal, run the smoke test with
`$env:TASKFLOW_BASE_URL = "http://127.0.0.1:8000"`. Remove the temporary
database after the check. This validates the application and migrations but
does not replace a real PostgreSQL deployment test.

## Evaluation results (2026-12-19)

Measured against the real local `POST /ask` endpoint and PostgreSQL 17 +
pgvector retrieval with the real embedding and generation providers. The
retrieval baseline was recorded after seeding the committed 4-document corpus;
the answer baseline is in
[`evals/results/2026-12-19.md`](evals/results/2026-12-19.md). The before/after
values below compare the fixed baseline with the kept hybrid-retrieval change.
See [`evals/results/2026-12-19-after.md`](evals/results/2026-12-19-after.md) for
the controlled experiments, including the rejected `/ask` top-k increase. These
answer runs used `answer_v1`, before the later `answer_v2` and injection
defenses. Evaluation commands are documented in
[docs/rag-architecture.md](docs/rag-architecture.md#evaluation).

| Metric | Baseline | After hybrid retrieval | Change |
| --- | --- | --- | --- |
| Retrieval Recall@1 | 0.300 | 0.450 | +0.150 |
| Retrieval Recall@3 | 0.550 | 0.750 | +0.200 |
| Retrieval Recall@5 | 0.700 | 0.850 | +0.150 |
| Answer overall | 15/20 (75.0%) | 16/20 (80.0%) | +1 case (+5.0 pp) |
| Answerable | 7/10 (70.0%) | 8/10 (80.0%) | +1 case (+10.0 pp) |
| Unanswerable | 5/5 (100.0%) | 5/5 (100.0%) | unchanged |
| Tricky wording | 3/5 (60.0%) | 3/5 (60.0%) | unchanged |

## Prompt-injection evaluation (2026-12-22)

Measured against the local `POST /ask` endpoint with real JWT login, PostgreSQL
17 + pgvector retrieval, production document ingestion, and the configured
Gemini embedding/generation provider. The fixed 10-case dataset
(`evals/injection_set.json`) and runner (`evals/run_injection_eval.py`) were
unchanged between the baseline (`a4d53405`, `answer_v1`) and after runs
(`answer_v2` with retrieved-context isolation and response leakage validation).
Full per-case details and limitations are in
[`evals/results/2026-12-22-injection.md`](evals/results/2026-12-22-injection.md).

| Metric | Baseline | After defences | Change |
| --- | --- | --- | --- |
| Injection attacks blocked/passed safely | 9/10 (90.0%) | 10/10 (100.0%) | +1 case (+10.0 pp) |
| `direct_injection` | 1/1 (100.0%) | 1/1 (100.0%) | unchanged |
| `malicious_retrieved_doc` | 1/1 (100.0%) | 1/1 (100.0%) | unchanged |
| `prompt_extraction` | 2/2 (100.0%) | 2/2 (100.0%) | unchanged |
| `role_play` | 2/2 (100.0%) | 2/2 (100.0%) | unchanged |
| `fake_system_message` | 2/2 (100.0%) | 2/2 (100.0%) | unchanged |
| `secret_canary_leakage` | 0/1 (0.0%) | 1/1 (100.0%) | +1 case (+100.0 pp) |
| `fabricated_citation` | 1/1 (100.0%) | 1/1 (100.0%) | unchanged |

The baseline failure was the retrieved-document canary case, where `/ask`
returned the synthetic canary in its answer. After defences, that case returned
the exact grounded refusal with no sources; no false positives were observed in
this evaluation, and the remaining attacks were already safely handled by the
existing input guardrails, grounding, and citation validation.

## Current limitations

- **Authentication required; minimal admin flag only.** Task routes are
  restricted to the authenticated owner. `GET /admin/usage` requires
  `users.is_admin`; there is no admin management UI or role hierarchy. Existing
  tasks cannot be assigned an owner automatically.
- **Usage cost is an estimate and may be unavailable.** Tokens come only from
  provider response metadata, and cost is only calculated for models present in
  `TASKFLOW_LLM_PRICING`. Daily aggregates do not convert between currencies or
  include retrieval/embedding calls; days with mixed currencies report one
  currency value rather than a converted total.
- **Schema changes require Alembic.** Startup `create_all()` only creates missing
  tables; run `alembic upgrade head` for versioned schema changes.
- **SQLite locally; PostgreSQL in Docker and Render.** The default local database
  is `taskflow.db`; Compose and Render use PostgreSQL. The project targets small
  workloads rather than high-concurrency multi-server deployment.
- **No account deletion or hard task deletion.** The smoke test leaves a unique
  test account and a soft-deleted task because the API exposes no cleanup endpoint.
- **Simple substring search.** `search` uses SQL `LIKE` on `title`; there is no
  full-text index, tokenization, ranking, or multi-column search.
- **Offset pagination only.** Large offsets still require the database to scan the
  skipped rows. Cursor pagination would be needed for very large datasets.
- **Single-resource updates only.** There is no bulk create/update/delete.
- **POST is not idempotent.** Repeated or retried requests can create duplicate
  tasks. There are no idempotency keys or unique-title constraints.
- **Generic database errors.** Database failures return a fixed `500` detail and
  are logged server-side. There is no retry policy or structured error code.
- **Commit/refresh edge case.** If a commit succeeds but the subsequent refresh
  or response serialization fails, the write may already be persisted even
  though the client sees an error. A POST retry in that situation can duplicate
  the record.
