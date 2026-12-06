# Request trace: authenticated `POST /ai/ask`

This document follows the implementation in this repository. It traces one
authenticated request through the FastAPI route, JWT dependency, request
validation, Gemini service, structured-output parsing, Pydantic validation, and
the final HTTP response.

Example request used for the trace:

```http
POST /ai/ask HTTP/1.1
Host: 127.0.0.1:8000
Authorization: Bearer <signed-jwt>
Content-Type: application/json
X-Request-ID: trace-example

{"prompt":"Draft a three-step release checklist."}
```

The provider call is described from the implemented code. The automated tests
exercise the same path with an offline fake provider, so this trace does not
require a real Gemini key or a paid network call.

## 1. HTTP request reaches FastAPI

- **Transport:** Uvicorn receives the HTTP request and passes it to the FastAPI
  `app` created in `main.py` (`app = FastAPI(...)`, `main.py`).
- **Middleware:** `main.log_request` (`main.py`) runs before route handling. It:
  - resolves or creates a safe `X-Request-ID`;
  - stores it on `request.state.request_id`;
  - starts a duration timer;
  - logs only method, path, status, duration, and request ID.
- **Route:** FastAPI matches `POST /ai/ask` to `main.ask_ai` (`main.py`). The
  route is declared with `response_model=AIAnswer` and the `AI` tag.

The middleware does not log request bodies, headers, cookies, prompts, answers,
or API keys.

## 2. Authentication and JWT validation

The route declares this parameter:

```python
current_user: CurrentUser
```

`CurrentUser` is defined in `main.py` as:

```python
CurrentUser = Annotated[User, Depends(get_current_active_user)]
```

The actual authentication path is:

1. `deps.bearer_scheme` is an `OAuth2PasswordBearer` configured with
   `tokenUrl="/auth/login"` and `auto_error=False`. It extracts the Bearer token.
2. `deps.get_current_active_user(credentials, db)` runs as the FastAPI
   dependency.
3. If no token was supplied, `deps._unauthorized()` raises a `401` with
   `{"detail": "Could not validate credentials"}` and
   `WWW-Authenticate: Bearer`.
4. `deps.get_jwt_secret()` reads `TASKFLOW_JWT_SECRET`. There is no fallback
   secret. A missing or blank secret returns `500` with
   `{"detail": "Authentication is not configured"}`.
5. `security.decode_access_token(token, secret)` calls PyJWT with:
   - algorithm allow-list `["HS256"]`;
   - required claims `sub`, `iat`, and `exp`;
   - signature and expiry verification.
6. `get_current_active_user` requires `sub` to be a decimal string, parses it as
   a positive signed 64-bit integer, then loads the matching `models.User` with
   `db.get(User, user_id)`.
7. A missing, malformed, expired, tampered, wrong-secret, invalid-subject, or
   nonexistent-user token all produce the same generic `401`. The client cannot
   choose a user through the request body, query string, or headers.

No database task ownership check is involved here; `/ai/ask` only requires an
authenticated `User`. The authenticated user is resolved before `main.ask_ai`
executes.

## 3. Request body validation

The request body is parsed into `main.AskRequest` (`main.py`), a Pydantic model:

```python
class AskRequest(BaseModel):
    prompt: str = Field(
        min_length=1,
        max_length=AI_PROMPT_MAX_LENGTH,
        ...
    )

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt must not be empty or whitespace-only")
        return value
```

`AI_PROMPT_MAX_LENGTH` is `2000`. The validator trims surrounding whitespace and
rejects a blank prompt after trimming.

If validation fails, `main.handle_request_validation_error` handles FastAPI's
`RequestValidationError` and returns the project's standard response:

```json
{
  "error": "validation_error",
  "fields": [
    {
      "field": "prompt",
      "message": "String should have at least 1 character"
    }
  ]
}
```

The tests cover missing, empty, whitespace-only, too-long, `null`, and
wrong-type prompts. In those cases the route and AI service are not invoked.

The prompt is untrusted input. It is never concatenated into the application
instructions; `AIService` sends it separately as the provider `input`.

## 4. Route handler and service invocation

The route implementation is `main.ask_ai` in `main.py`:

```python
async def ask_ai(
    ask: AskRequest,
    current_user: CurrentUser,
    ai_service: Annotated[AIService, Depends(get_ai_service)],
) -> AIAnswer:
    try:
        return await ai_service.ask(ask.prompt)
    except AIServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.public_detail,
        ) from None
```

The relevant objects are:

- `AskRequest` — validated user input;
- `User` — the authenticated user from the JWT;
- `AIService` — the provider wrapper defined in `ai_service.py`;
- `AIAnswer` — the validated response model.

`get_ai_service()` (`ai_service.py`) is cached with `@lru_cache(maxsize=1)`. It
reads `GEMINI_API_KEY` and `GEMINI_MODEL` with `os.getenv`, then creates one
`AIService` instance per process. The application startup path calls
`main.load_local_environment()` before `log_ai_configuration()` initializes the
cached service.

## 5. Gemini provider request

`AIService.ask` (`ai_service.py`) performs the provider call:

1. `AIService._get_client()` checks for a non-empty API key. If the key is
   missing, it raises `AIServiceNotConfigured` before any network client is
   created.
2. The first real call creates a `google.genai.Client` with:
   - the configured API key;
   - a **20-second** timeout (`DEFAULT_TIMEOUT_SECONDS = 20.0`, converted to
     milliseconds for `types.HttpOptions`);
   - one provider attempt (`types.HttpRetryOptions(attempts=1)`).
3. The reused client calls:

```python
await client.aio.interactions.create(
    model=self._model,
    system_instruction=AI_INSTRUCTIONS,
    input=prompt,
    generation_config={"max_output_tokens": AI_MAX_OUTPUT_TOKENS},
    response_format=AI_RESPONSE_FORMAT,
    store=False,
)
```

The provider is the Google Gemini Interactions API. `AI_MAX_OUTPUT_TOKENS` is
`5000`. `store=False` prevents provider-side conversation retention.

The request separates trusted and untrusted text:

- `AI_INSTRUCTIONS` contains the application's instructions and is sent through
  `system_instruction`.
- `prompt` contains the user's text and is sent through `input`.

`AI_RESPONSE_FORMAT` asks for JSON text constrained by the schema derived from
`AIAnswer`:

```python
AI_RESPONSE_FORMAT = {
    "type": "text",
    "mime_type": "application/json",
    "schema": AI_ANSWER_SCHEMA,
}
```

`AI_ANSWER_SCHEMA` comes from `_provider_schema(AIAnswer.model_json_schema())`.
The helper removes cosmetic OpenAPI keys (`title` and `example`) while keeping
the structural schema and field descriptions.

## 6. Structured JSON response parsing

When the provider returns, `AIService.ask` calls:

1. `_extract_output_text(interaction)`:
   - reads `interaction.output_text`;
   - rejects a missing, non-string, or whitespace-only value with
     `AIProviderResponseError`.
2. `_parse_answer(text)`:
   - calls `json.loads(text)`;
   - rejects malformed JSON;
   - rejects a JSON value that is not an object;
   - passes the object to `AIAnswer.model_validate(payload)`.

Malformed JSON, a non-object payload, missing fields, wrong field types, and a
blank answer all become `AIStructuredOutputError`. That class inherits from
`AIProviderResponseError`, so the public response is safe and consistent.

## 7. Pydantic validation of the answer

The response contract is `AIAnswer` in `ai_service.py`:

| Field | Type | Validation |
| --- | --- | --- |
| `answer` | `str` | Trimmed; blank values rejected |
| `source_refs` | `list[str]` | Each entry trimmed; empty entries dropped |
| `uncertainty` | `str` | Trimmed |

The validators are:

- `AIAnswer._require_answer`;
- `AIAnswer._clean_source_refs`;
- `AIAnswer._trim_uncertainty`.

The route's `response_model=AIAnswer` means FastAPI serializes the validated
model rather than returning arbitrary provider text. The tests confirm that the
provider schema requires all three fields and that `source_refs` is an array of
strings.

## 8. Safe API response or error

### Success

A valid provider response returns `200` with the `AIAnswer` JSON:

```json
{
  "answer": "## Release checklist\n\n1. Freeze scope.\n2. Verify.\n3. Ship.",
  "source_refs": [],
  "uncertainty": "Assumes the release window is unchanged."
}
```

### Controlled failures

`AIService.ask` maps provider and parsing failures to `AIServiceError`
subclasses. `main.ask_ai` converts those to `HTTPException` using the public
status and detail only.

| Failure | Service exception | HTTP response |
| --- | --- | --- |
| No API key | `AIServiceNotConfigured` | `503` `{"detail":"AI service is not configured"}` |
| Provider rate limit | `AIProviderRateLimited` | `429` `{"detail":"AI service rate limit exceeded"}` |
| Provider timeout | `AIProviderTimeout` | `504` `{"detail":"AI service timed out"}` |
| Provider authentication/permission failure | `AIProviderAuthenticationFailed` | `502` `{"detail":"AI service unavailable"}` |
| Provider connection/status/API failure | `AIProviderUnavailable` | `502` `{"detail":"AI service unavailable"}` |
| Empty or unusable provider output | `AIProviderResponseError` | `502` `{"detail":"AI service returned an invalid response"}` |
| Malformed JSON or invalid structured output | `AIStructuredOutputError` | `502` `{"detail":"AI service returned an invalid response"}` |

The route raises with `from None` so provider exception text is not chained into
the HTTP response. `AIService._log_failure` logs only the model name, request ID,
coarse outcome, duration, status code, and exception type. It does not log the
prompt, answer, key, or raw provider body.

If an unexpected exception escapes the route, `main.handle_unexpected_exception`
returns the generic `500` body `{"detail":"Internal server error"}` and logs a
redacted diagnostic. The AI-specific tests assert that malformed provider output
and provider failures do not become unhandled `500` responses and do not expose
provider text.

## Configuration: `GEMINI_API_KEY` and `GEMINI_MODEL`

### Local `.env` loading

`main.load_local_environment()` runs during the FastAPI lifespan:

```python
DOTENV_PATH = PROJECT_DIR / ".env"
load_dotenv(DOTENV_PATH, override=False)
```

`override=False` means values already present in the process environment win over
the file. The application loads `.env` itself, so the documented local command
does not use Uvicorn's `--env-file` option.

`log_ai_configuration()` logs only:

```text
ai.configuration key_configured=<bool> model=<model> model_source=<source>
```

It never logs the key itself.

### Variables

| Variable | Behavior |
| --- | --- |
| `GEMINI_API_KEY` | Read by `ai_service.get_ai_service()`. A blank or missing value disables provider access and produces a controlled `503`. |
| `GEMINI_MODEL` | Optional. Read by `get_ai_service()`; blank falls back to `DEFAULT_GEMINI_MODEL`, currently `gemini-3.5-flash-lite`. |

### `.env` and `.env.example`

- `.env` is the local runtime file. It may contain a real Gemini key, the JWT
  signing secret, and local database settings. It is ignored by Git through
  `.gitignore` and excluded from the Docker build context through
  `.dockerignore`.
- `.env.example` is the tracked template. It contains placeholders and an empty
  `GEMINI_API_KEY`, plus `GEMINI_MODEL=gemini-3.5-flash-lite`.
- Process or deployment environment variables take precedence over `.env`
  because the loader does not override them.

### Why secrets must never be committed

A committed key or signing secret can be copied from repository history, CI
logs, forks, build contexts, screenshots, or support dumps. Even a later removal
does not remove it from Git history. API keys should be supplied as deployment
secrets or local `.env` values; `.env.example` must contain placeholders only.
The JWT secret has the same rule because anyone who knows it can sign tokens for
any user ID.

## Why LLM output must be validated

The provider response is untrusted data, not a trusted function return value. It
can be malformed JSON, omit fields, use the wrong types, return an empty answer,
or contain text that was influenced by untrusted user input. The application
must validate the response before showing it to a user or using it in later
logic.

`AIAnswer` and `_parse_answer` enforce that boundary:

- the response must be a JSON object;
- required fields must exist;
- fields must have the expected types;
- the answer must be non-blank;
- source references are cleaned;
- failures become controlled API errors rather than raw output.

This is separate from request validation: `AskRequest` protects the input, while
`AIAnswer` protects the output.

## How provider failures and malformed responses are handled

The service catches provider transport, timeout, authentication, rate-limit, and
status errors, then raises domain errors with public messages. Malformed or empty
output is caught after the provider call and mapped to
`AIStructuredOutputError`. The route converts domain errors to HTTP responses
with only the safe `detail` string. The generic exception handler is a final
safety net for anything unexpected.

The offline tests use a fake provider and cover:

- a valid structured response;
- malformed JSON;
- an empty provider response;
- missing required fields;
- wrong field types;
- a blank answer;
- provider `429`;
- provider `500`;
- provider timeout;
- missing authentication;
- missing `GEMINI_API_KEY`;
- invalid request prompts.

No test makes a real Gemini call or requires a real API key.
