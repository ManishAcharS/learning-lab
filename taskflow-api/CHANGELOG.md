# Changelog

All notable changes to TaskFlow API are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases use
[Semantic Versioning](https://semver.org/).

Baseline: the project had no Git tag for v0.1.0. The v0.1 baseline is the
release-preparation commit `817aa3f7` ("chore: prepare TaskFlow for release"),
which contained unauthenticated task CRUD backed by SQLite.

## [Unreleased]

### Added

- **Structured request logging** with HTTP method, path, status code, duration,
  and a request/correlation ID. Headers, cookies, query strings, and bodies are
  never logged.
- **`X-Request-ID` correlation support**: safe caller-supplied IDs are reused,
  unsafe values are replaced, and the effective ID is returned on every response.
- **Generic unexpected-exception handling** that returns
  `{"detail": "Internal server error"}` with the request ID, while logging only a
  bounded, redacted diagnostic.
- **Focused observability tests** for successful request logs, request IDs,
  credential redaction, safe unexpected errors, and database error metadata.
- **OpenAPI regression tests** that validate the generated and committed schemas
  and assert they stay in sync. `openapi-spec-validator` is now pinned in
  `requirements-dev.txt` so the check is reproducible.
- **Docker packaging regression test** that verifies every runtime module is
  included in the image's explicit COPY allow-list.
- **AI project assistant**: authenticated `POST /ai/ask` backed by the official
  `google-genai` SDK and the Gemini Interactions API. Application instructions
  are sent separately from untrusted user input, prompts are limited to 2,000
  characters, and the route returns a validated
  `{"answer", "source_refs", "uncertainty"}` document.
- **Gemini structured outputs**: `/ai/ask` requests JSON constrained by the
  Pydantic `AIAnswer` schema, then parses and validates the provider response
  before returning it. Malformed JSON, missing fields, wrong field types, blank
  answers, and provider failures become safe domain errors instead of leaked
  provider text or tracebacks. Focused mocked-provider tests cover each case.
- **AI service seam**: a single process-wide `AIService` reuses one Gemini
  `Client` through its async interface, with a 20-second timeout and automatic
  retries disabled. `GEMINI_API_KEY` and `GEMINI_MODEL` configure the provider,
  and a missing key returns a controlled `503` without contacting the provider.
- **Focused AI tests** using an injected fake provider for success, missing
  credentials, invalid input, timeout, rate-limit, authentication, connection,
  provider, and malformed-response failures, plus instruction/input separation
  and log-redaction checks. No test requires a real key or makes a paid call.
- **Browser UI served by FastAPI** at `/`: a responsive sign-in/registration
  screen, an authenticated task dashboard, and a chat workspace for `/ai/ask`.
  It uses only HTML, CSS, and vanilla JavaScript, keeps the JWT in
  `sessionStorage`, attaches the Bearer header automatically, renders messages
  with DOM text nodes, and handles 401, 422, 429, 502, 503, 504, and network
  failures without exposing secrets.
- **Task dashboard** as the default screen after sign-in: lists only the
  authenticated user's tasks through the existing `/tasks` API, supports
  creating and editing title/description, completing or reopening a task, and
  deleting after confirmation. Loading, empty, and error states are included,
  and the assistant is available as a separate navigation section.
- **Offline AI failure coverage** for normal structured output, malformed JSON,
  empty provider output, HTTP 429, HTTP 500, and provider timeouts. The tests
  inject fake provider clients and require no Gemini key or network call.
- **Safe Markdown answer rendering** for headings, paragraphs, emphasis, lists,
  task items, quotes, rules, inline code, fenced code, spacing, and line breaks.
  Escaped Markdown and HTML entities are normalized, and model output is never
  assigned to `innerHTML`.
- **Light/dark theme toggle** persisted in `localStorage`, plus browser-local
  conversation history with a sidebar, New conversation, switching, and
  per-conversation deletion. History is stored only in the browser.
- **UI regression tests** for the `/` route, CSS/JS serving, OpenAPI and docs
  compatibility, the full registration → form login → `/auth/me` → `/ai/ask`
  flow, duplicate registration, invalid/expired tokens, and validation errors.

### Changed

- Database and unexpected errors are logged with exception type and safe driver
  metadata instead of raw tracebacks, SQL parameters, or connection strings.
- Missing JWT configuration is now logged as an operational error.
- `TASKFLOW_LOG_LEVEL` controls the application logger level (default `INFO`).
- Coverage now includes `observability.py` and `ai_service.py`; the latest saved
  summary is `docs/coverage-2026-12-03.txt`.
- `google-genai==3.7.0` is pinned in `requirements.txt` for the Interactions API
  client; the previous OpenAI SDK dependency was removed.
- `python-dotenv==1.2.4` is pinned so a bare local `uvicorn` start loads
  `taskflow-api/.env` without overriding real deployment environment variables.
- The default Gemini model is now `gemini-3.5-flash-lite`; the provider reports
  that `gemini-2.5-flash` is no longer available to new users.

### Fixed

- The Docker image now copies `observability.py`. Without it, the container
  would start and then fail with `ModuleNotFoundError` because the API imports
  request-logging helpers.
- The Docker image now copies `ai_service.py` so `/ai/ask` imports succeed
  inside the container.
- Gemini Interactions requests now send `generation_config` as a plain mapping
  accepted by `google-genai==3.7.0`. Passing the high-level
  `types.GenerationConfig` made the SDK's request-body union fall through to the
  agent variant and fail with a misleading
  `CreateAgentInteraction.agent Field required` error.
- Gemini HTTP failures now map from the Interactions API's compat error classes
  (`_interactions_errors`) instead of the unrelated high-level
  `google.genai.errors` classes, restoring controlled timeout, rate-limit, and
  authentication responses.
- Local API startup now loads `taskflow-api/.env`, so the documented local
  workflow no longer depends on variables being exported into the shell. A
  provider `400` caused by an invalid API key still maps to the safe `502`
  response and its provider message is never logged.
- Startup now initializes the cached AI service after `.env` loading and logs
  only whether a key exists plus the selected model. `uvicorn --reload` does not
  watch `.env` by default; use `--reload-include .env` locally to avoid keeping a
  stale model after editing the file.
- The AI startup diagnostic now includes `model_source=process|dotenv|default`.
  A shell-exported `GEMINI_MODEL` intentionally wins over `.env`, and the source
  label makes that override visible instead of looking like a stale file value.
- A fresh-interpreter regression test reproduces a process-level
  `GEMINI_MODEL=gemini-2.5-flash` override against a `.env` containing
  `gemini-3.5-flash-lite` and verifies both the service and diagnostic use the
  process value for the same cached dependency `/ai/ask` receives.
- Local Windows startup no longer tries to resolve the Docker Compose `db`
  hostname. A Compose-style `DATABASE_URL` is ignored outside a container and
  the existing SQLite file is used; inside Compose the same URL is honored.
- Docker Compose now builds the API's PostgreSQL URL from `POSTGRES_*` and the
  `db` service name, so a local SQLite `DATABASE_URL` cannot break the container.
- `.env.example` now defaults local development to SQLite instead of a
  Compose-only `db` URL.
- Startup logs `database.configuration backend=... source=...` without a URL,
  username, password, or database name.
- Assistant Markdown now handles escaped headings and asterisks plus HTML
  entities such as `&#x20;`, keeps paragraph line breaks, and renders malformed
  checklists as readable task items instead of raw syntax.

### Security

- Request logs exclude `Authorization`, `Cookie`, API keys, passwords, JWTs, and
  query strings.
- Logged exception text is redacted and stripped of control characters to prevent
  credential leakage and log-line forgery.
- Unexpected error responses never include tracebacks, SQL, or exception text.
- AI request logs contain only the model, request ID, duration, and outcome;
  prompts, answers, API keys, and raw provider responses are never logged.
- Provider exception text is never forwarded to clients; failures map to fixed,
  safe `429`, `502`, `503`, and `504` details.

## [0.2.0] - 2026-11-28

### Added

- **Authentication and profiles**
  - `POST /auth/register` creates an account with a unique, normalized email and
    an Argon2id password hash.
  - `POST /auth/login` implements the OAuth2 password flow and issues an HS256
    Bearer JWT.
  - `GET /auth/me` returns the authenticated user's safe public profile.
- **Per-user ownership and tenant isolation** for every task route, including
  `403` for another user's task and `404` for missing or soft-deleted tasks.
- **Task querying** on `GET /tasks`: filtering by completion state,
  case-insensitive title search, allow-listed sorting, and offset pagination
  with `X-Total-Count`, `X-Limit`, and `X-Offset` response headers.
- **Strict task schemas** for create and partial update, including title,
  description, due-date, status/completed consistency, and a standardized `422`
  validation response.
- **Soft deletion and restore** through `DELETE /tasks/{task_id}` and
  `POST /tasks/{task_id}/restore`, backed by a `deleted_at` column and Alembic
  revisions.
- **Task comments** through `POST /tasks/{task_id}/comments` and
  `GET /tasks/{task_id}/comments`, with ownership checks and paginated,
  newest-first listing.
- **Database-aware health check** at `GET /health`, returning `200` when
  `SELECT 1` succeeds and a safe `503` body when the database is unreachable.
- **Alembic migrations** for the baseline schema, task soft deletion, and the
  comments table.
- **Docker deployment assets**: a multi-stage `python:3.12-slim` image running as
  a non-root user, a Compose stack with PostgreSQL readiness checks, and
  environment-based configuration documented in `.env.example`.
- **OpenAPI documentation** for every implemented operation, with summaries,
  descriptions, authentication requirements, response codes, and request/response
  examples. The generated schema is saved at `docs/openapi.json`.

### Changed

- The application reads `DATABASE_URL` from the environment while retaining the
  existing local SQLite file as the default.
- `GET /health` now reports database readiness and includes a `database` field.
- Task boolean defaults use the portable SQL literal `false`, allowing the same
  schema to run on SQLite and PostgreSQL.
- The API metadata now reports version `0.2.0`.
- README endpoint and deployment documentation now reflect the implemented API.

### Security

- Passwords are hashed with Argon2id and never returned by the API.
- JWTs require an explicit `TASKFLOW_JWT_SECRET`; there is no fallback signing
  key.
- Login is limited to five requests per minute per client IP.
- Ownership failures do not reveal another user's task contents or identity.
- Health and database error responses do not expose connection strings,
  credentials, stack traces, or internal exception details.

### Development

- Expanded the test suite to cover authentication, ownership, validation, soft
  deletion, comments, rate limiting, health checks, and database helpers.
- Added `pytest-cov` and saved the current coverage summary at
  `docs/coverage-2026-11-28.txt`.

## [0.1.0] - Baseline (untagged)

- Task CRUD over SQLite using FastAPI, Pydantic 2, and SQLAlchemy 2.x.
- Request-scoped database sessions and generic database error handling.
- Basic health endpoint and automated CRUD tests.
