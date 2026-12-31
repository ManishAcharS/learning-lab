import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal

from dotenv import dotenv_values, load_dotenv
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.staticfiles import StaticFiles
from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    field_validator,
    model_validator,
)
from slowapi.errors import RateLimitExceeded
from sqlalchemy import func, or_, select, text, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from ai_service import AIAnswer, AIService, AIServiceError, get_ai_service
from app.ai.ingest import (
    ACTIVE_INGEST_STATUSES,
    INGEST_STATUS_PENDING,
    content_hash,
    run_ingestion_job,
)
from app.api.admin_usage import router as admin_usage_router
from app.api.ask import router as ask_router
from app.api.ask_stream import router as ask_stream_router
from app.api.documents import router as documents_router
from app.api.search import router as search_router
from app.services.guardrails import GuardrailStatus, evaluate_input
from database import (
    DATABASE_BACKEND,
    DATABASE_SOURCE,
    get_db,
    init_db,
)
from deps import (
    AUTHENTICATION_ERROR_DETAIL,
    get_current_active_user,
    get_jwt_secret,
)
from document_uploads import (
    DocumentUpload,
    DocumentUploadError,
    process_upload,
)
from embedding_service import EmbeddingService, get_embedding_service
from models import Comment, Document, Task, User
from observability import (
    REQUEST_ID_HEADER,
    configure_logging,
    current_request_id,
    database_error_context,
    get_logger,
    request_log_fields,
    reset_request_id,
    resolve_request_id,
    safe_exception_summary,
    safe_exception_traceback,
    safe_request_path,
    set_request_id,
)
from rate_limit import (
    RATE_LIMIT_ERROR_DETAIL,
    limiter,
    rate_limit_exceeded_handler,
)
from security import create_access_token, hash_password, verify_password


PROJECT_DIR = Path(__file__).resolve().parent
DOTENV_PATH = PROJECT_DIR / ".env"
STATIC_DIR = PROJECT_DIR / "static"
INDEX_FILE = STATIC_DIR / "index.html"
FRONTEND_DIR = PROJECT_DIR / "frontend"
GEMINI_MODEL_ENV_VAR = "GEMINI_MODEL"
AI_MODEL_SOURCE = "default"


def load_local_environment() -> None:
    """Load local `.env` values without overriding deployment variables.

    Docker Compose reads `.env` itself, but a bare ``uvicorn main:app`` does
    not. Loading the project file here makes the documented local workflow work
    while keeping real environment variables and production secrets authoritative.

    The model source is recorded so startup can explain why a process-level
    ``GEMINI_MODEL`` wins over the project file instead of silently doing so.
    """
    global AI_MODEL_SOURCE

    process_model = os.getenv(GEMINI_MODEL_ENV_VAR, "").strip()
    try:
        file_values = dotenv_values(DOTENV_PATH)
        file_model = (file_values.get(GEMINI_MODEL_ENV_VAR) or "").strip()
    except OSError:
        file_model = ""

    load_dotenv(DOTENV_PATH, override=False)
    configured_model = os.getenv(GEMINI_MODEL_ENV_VAR, "").strip()

    if not configured_model:
        AI_MODEL_SOURCE = "default"
    elif process_model and process_model != file_model:
        AI_MODEL_SOURCE = "process"
    else:
        AI_MODEL_SOURCE = "dotenv"


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_local_environment()
    configure_logging()
    # Initialize the cached AI service only after .env and process environment
    # values are settled, and log the selected model without exposing the key.
    log_ai_configuration()
    log_database_configuration()
    # SQLite local/test databases may create missing tables at startup. On
    # PostgreSQL this is intentionally a no-op because Alembic owns the schema.
    init_db()
    yield


app = FastAPI(
    title="TaskFlow API",
    version="0.2.0",
    description=(
        "Task management REST API with JWT authentication, per-user task "
        "ownership, filtering, pagination, soft deletion, comments, and a "
        "database-aware health check."
    ),
    openapi_tags=[
        {
            "name": "Health",
            "description": "Unauthenticated API liveness and database readiness.",
        },
        {
            "name": "Authentication",
            "description": "Registration, login, and the authenticated profile.",
        },
        {
            "name": "Tasks",
            "description": (
                "Authenticated task CRUD, filtering, pagination, and soft-delete "
                "restore. Ownership is taken from the JWT and every query is "
                "scoped to the current user."
            ),
        },
        {
            "name": "Comments",
            "description": (
                "Authenticated comments on active tasks owned by the current user."
            ),
        },
        {
            "name": "AI",
            "description": (
                "Authenticated project-planning advice from the external LLM "
                "provider. Prompts and answers are never logged."
            ),
        },
        {
            "name": "Search",
            "description": (
                "Authenticated pgvector similarity search over document chunks. "
                "Ownership is enforced inside the SQL query; client-supplied "
                "document IDs are a filter only."
            ),
        },
        {
            "name": "Ask",
            "description": (
                "Authenticated grounded question answering over the caller's "
                "own retrieved document chunks with validated citations."
            ),
        },
        {
            "name": "Admin",
            "description": "Administrator-only operational reporting endpoints.",
        },
    ],
    lifespan=lifespan,
)

# SlowAPI keeps its limiter on app.state and needs the matching exception
# handler for RateLimitExceeded. Only decorated routes consume the limit.
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)

# Similarity search and grounded answering live in their own routers but share
# the application's authentication dependency, request validation handler, and
# error conventions.
app.include_router(search_router)
app.include_router(ask_router)
app.include_router(ask_stream_router)
app.include_router(documents_router)
app.include_router(admin_usage_router)

logger = get_logger()

# The browser UI is served by the same FastAPI process. Mounting assets under
# /static keeps API routes, /docs, and /openapi.json untouched.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
# The streaming chat client lives in its own static directory and is served at
# /frontend/ with html=True so the directory index resolves to index.html.
app.mount(
    "/frontend",
    StaticFiles(directory=FRONTEND_DIR, html=True),
    name="frontend",
)


@app.get("/", include_in_schema=False)
def serve_app_ui():
    """Serve the single-page TaskFlow AI browser client."""
    return FileResponse(INDEX_FILE, media_type="text/html")


def log_ai_configuration() -> None:
    """Log safe AI configuration details after environment loading."""
    ai_service = get_ai_service()
    logger.info(
        "ai.configuration key_configured=%s model=%s model_source=%s",
        ai_service.is_configured,
        ai_service.model,
        AI_MODEL_SOURCE,
        extra={
            "ai_model": ai_service.model,
            "ai_key_configured": ai_service.is_configured,
            "ai_model_source": AI_MODEL_SOURCE,
        },
    )


def log_database_configuration() -> None:
    """Log only the selected database backend and safe source label."""
    logger.info(
        "database.configuration backend=%s source=%s",
        DATABASE_BACKEND,
        DATABASE_SOURCE,
        extra={
            "database_backend": DATABASE_BACKEND,
            "database_source": DATABASE_SOURCE,
        },
    )


DATABASE_ERROR_DETAIL = "Database operation failed"
INTERNAL_ERROR_DETAIL = "Internal server error"
OWNERSHIP_ERROR_DETAIL = "Not authorized to access this task"


@app.middleware("http")
async def log_request(request: Request, call_next):
    """Log one safe completion record and attach a correlation ID.

    Headers, cookies, query strings, and request bodies are never included.
    Validation, authentication, rate-limit, and database handlers run normally
    before this middleware sees a response. Only otherwise-unhandled exceptions
    are converted here so raw tracebacks cannot reach the server log.
    """
    request_id = resolve_request_id(request.headers.get(REQUEST_ID_HEADER))
    request.state.request_id = request_id
    token = set_request_id(request_id)
    started_at = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception as exc:
        duration_ms = (time.perf_counter() - started_at) * 1000
        fields = request_log_fields(
            request,
            status_code=500,
            duration_ms=duration_ms,
            request_id=request_id,
        )
        logger.error(
            "request.failed method=%s path=%s status=%s duration_ms=%s "
            "request_id=%s error_type=%s error=%s detail=%s",
            fields["method"],
            fields["path"],
            fields["status_code"],
            fields["duration_ms"],
            fields["request_id"],
            type(exc).__name__,
            safe_exception_summary(exc),
            safe_exception_traceback(exc),
            extra={**fields, "error_type": type(exc).__name__},
        )
        # Returning here keeps the raw exception out of the server's default
        # traceback logger, which could otherwise print SQL parameters or
        # connection strings. The sanitized diagnostic is already logged above.
        response = JSONResponse(
            status_code=500,
            content={"detail": INTERNAL_ERROR_DETAIL},
        )
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
    else:
        duration_ms = (time.perf_counter() - started_at) * 1000
        fields = request_log_fields(
            request,
            status_code=response.status_code,
            duration_ms=duration_ms,
            request_id=request_id,
        )
        logger.info(
            "request.completed method=%s path=%s status=%s duration_ms=%s "
            "request_id=%s",
            fields["method"],
            fields["path"],
            fields["status_code"],
            fields["duration_ms"],
            fields["request_id"],
            extra=fields,
        )
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
    finally:
        reset_request_id(token)


VALIDATION_ERROR_CODE = "validation_error"
VALIDATION_LOCATION_PREFIXES = {"body", "query", "path", "header", "cookie"}


def format_validation_field(location: tuple[object, ...]) -> str:
    """Turn a Pydantic error location into a stable public field path."""
    # Strip only FastAPI's leading request location (body/query/path/...), so a
    # real field that happens to be named like one of those keeps its name.
    parts = list(location)
    if parts and parts[0] in VALIDATION_LOCATION_PREFIXES:
        parts = parts[1:]
    if not parts:
        return "request"

    field = ""
    for part in parts:
        if isinstance(part, int):
            field += f"[{part}]"
        else:
            field = f"{field}.{part}" if field else str(part)
    return field


def readable_validation_message(error: dict) -> str:
    """Use Pydantic's message text without exposing inputs or exception objects."""
    message = str(error.get("msg", "Invalid value"))
    # Pydantic prefixes custom validator failures with this internal wording.
    if message.startswith("Value error, "):
        message = message[len("Value error, "):]
    return message


@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(
    request: Request,
    exc: RequestValidationError,
):
    """Return one consistent 422 shape for every endpoint's validation errors."""
    fields = [
        {
            "field": format_validation_field(tuple(error.get("loc", ()))),
            "message": readable_validation_message(error),
        }
        for error in exc.errors()
    ]
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={
            "error": VALIDATION_ERROR_CODE,
            "fields": fields,
        },
    )

DbSession = Annotated[Session, Depends(get_db)]
CurrentUser = Annotated[User, Depends(get_current_active_user)]

UNAUTHORIZED_RESPONSE = {
    "description": "Missing, invalid, expired, or user-less Bearer token.",
    "content": {
        "application/json": {
            "example": {"detail": AUTHENTICATION_ERROR_DETAIL},
        }
    },
}
FORBIDDEN_RESPONSE = {
    "description": "The task exists but belongs to another user.",
    "content": {
        "application/json": {
            "example": {"detail": OWNERSHIP_ERROR_DETAIL},
        }
    },
}
NOT_FOUND_RESPONSE = {
    "description": "No active task exists with the requested ID.",
    "content": {
        "application/json": {
            "example": {"detail": "Task not found"},
        }
    },
}
DOCUMENT_OWNERSHIP_ERROR_DETAIL = "Not authorized to access this document"
DOCUMENT_NOT_FOUND_RESPONSE = {
    "description": "No persisted document exists with the requested ID.",
    "content": {
        "application/json": {
            "example": {"detail": "Document not found"},
        }
    },
}
DOCUMENT_FORBIDDEN_RESPONSE = {
    "description": "The document exists but belongs to another user.",
    "content": {
        "application/json": {
            "example": {"detail": DOCUMENT_OWNERSHIP_ERROR_DETAIL},
        }
    },
}
VALIDATION_RESPONSE = {
    "description": "Request body, query, or path validation failed.",
    "content": {
        "application/json": {
            "example": {
                "error": "validation_error",
                "fields": [
                    {
                        "field": "title",
                        "message": "String should have at least 1 character",
                    }
                ],
            }
        }
    },
}
DATABASE_ERROR_RESPONSE = {
    "description": "A database operation failed; details are logged server-side.",
    "content": {
        "application/json": {
            "example": {"detail": DATABASE_ERROR_DETAIL},
        }
    },
}


class HealthResponse(BaseModel):
    """Safe health payload; never includes connection details."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "healthy",
                "message": "TaskFlow api is running",
                "database": "connected",
            }
        }
    )

    status: Literal["healthy", "unhealthy"] = Field(
        description="Overall API health.",
        examples=["healthy"],
    )
    message: str = Field(
        description="Human-readable status message.",
        examples=["TaskFlow api is running"],
    )
    database: Literal["connected", "unavailable"] = Field(
        description="Result of the lightweight database connectivity check.",
        examples=["connected"],
    )


@app.exception_handler(SQLAlchemyError)
async def handle_database_error(request: Request, exc: SQLAlchemyError):
    """Log safe database metadata and return a generic response.

    Raw exception text can contain connection strings or bound SQL parameters,
    so only the exception type and driver error code/constraint are logged.
    """
    request_id = getattr(request.state, "request_id", None) or current_request_id() or "-"
    logger.error(
        "database_error method=%s path=%s request_id=%s %s",
        request.method,
        safe_request_path(request),
        request_id,
        database_error_context(exc),
        extra={"error_type": type(exc).__name__, "request_id": request_id},
    )
    return JSONResponse(
        status_code=500,
        content={"detail": DATABASE_ERROR_DETAIL},
    )


@app.exception_handler(Exception)
async def handle_unexpected_exception(request: Request, exc: Exception):
    """Log a redacted diagnostic and return a safe JSON 500 response."""
    request_id = getattr(request.state, "request_id", None) or current_request_id()
    if not request_id:
        request_id = resolve_request_id(None)
        request.state.request_id = request_id

    logger.error(
        "unhandled_exception method=%s path=%s request_id=%s error_type=%s "
        "detail=%s",
        request.method,
        safe_request_path(request),
        request_id,
        type(exc).__name__,
        safe_exception_summary(exc),
        extra={"error_type": type(exc).__name__, "request_id": request_id},
    )
    response = JSONResponse(
        status_code=500,
        content={"detail": INTERNAL_ERROR_DETAIL},
    )
    response.headers[REQUEST_ID_HEADER] = request_id
    return response


def commit_changes(db: Session) -> None:
    """Commit pending changes, rolling back and hiding internals on failure."""
    try:
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "database commit failed request_id=%s %s",
            current_request_id() or "-",
            database_error_context(exc),
            extra={"error_type": type(exc).__name__},
        )
        raise HTTPException(
            status_code=500,
            detail=DATABASE_ERROR_DETAIL,
        ) from None


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Check API and database health",
    description=(
        "Returns API liveness together with a lightweight `SELECT 1` database "
        "readiness check. This endpoint is unauthenticated and never returns "
        "connection strings, credentials, or exception details."
    ),
    response_description="The API and database are reachable.",
    responses={
        503: {
            "description": "The API is running but the database is unreachable.",
            "content": {
                "application/json": {
                    "example": {
                        "status": "unhealthy",
                        "message": "TaskFlow api is running",
                        "database": "unavailable",
                    }
                }
            },
        }
    },
)
def health(db: DbSession):
    """Report API liveness and database readiness.

    The query is deliberately tiny and unauthenticated. Failures return a
    generic 503 body: no exception text, connection string, or credentials are
    ever included in the response.
    """
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        logger.error(
            "health check database query failed request_id=%s %s",
            current_request_id() or "-",
            database_error_context(exc),
            extra={"error_type": type(exc).__name__},
        )
        # End the failed transaction so nothing is reused by a later request.
        # A broken connection can also make rollback fail; the health response
        # must still be a generic 503 rather than a 500.
        try:
            db.rollback()
        except SQLAlchemyError as rollback_exc:
            logger.error(
                "health check rollback failed request_id=%s %s",
                current_request_id() or "-",
                database_error_context(rollback_exc),
                extra={"error_type": type(rollback_exc).__name__},
            )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unhealthy",
                "message": "TaskFlow api is running",
                "database": "unavailable",
            },
        )

    return {
        "status": "healthy",
        "message": "TaskFlow api is running",
        "database": "connected",
    }


class UserRegister(BaseModel):
    email: EmailStr = Field(
        description="Account email; stored lowercased and trimmed.",
        examples=["ada@example.com"],
    )
    password: str = Field(
        min_length=8,
        max_length=128,
        description="Plaintext password (8-128 characters), hashed with Argon2id.",
        examples=["CorrectHorseBatteryStaple!"],
    )

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("password")
    @classmethod
    def validate_password_not_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("password must not be empty or whitespace-only")
        return value


class UserRead(BaseModel):
    """Safe public user representation excluding secrets."""

    model_config = ConfigDict(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "id": 1,
                "email": "ada@example.com",
                "created_at": "2026-11-28T10:15:00Z",
            }
        },
    )

    id: int = Field(description="Stable numeric user ID.", examples=[1])
    email: EmailStr = Field(
        description="Account email address.",
        examples=["ada@example.com"],
    )
    created_at: datetime = Field(
        description="Account creation timestamp.",
        examples=["2026-11-28T10:15:00Z"],
    )


@app.post(
    "/auth/register",
    response_model=UserRead,
    status_code=status.HTTP_201_CREATED,
    tags=["Authentication"],
    summary="Register a new user",
    description=(
        "Creates an account with a unique email and an Argon2id password hash. "
        "Emails are normalized to lowercase. The response never includes the "
        "password or password hash."
    ),
    response_description="The newly created public user record.",
    responses={
        409: {
            "description": "The email is already registered.",
            "content": {
                "application/json": {
                    "example": {"detail": "Email already registered"},
                }
            },
        },
        422: VALIDATION_RESPONSE,
        500: DATABASE_ERROR_RESPONSE,
    },
)
def register(user_in: UserRegister, db: DbSession):
    # Check if email is already registered
    existing_user = db.scalar(select(User).where(User.email == user_in.email))
    if existing_user is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email already registered",
        )

    # Hash the password with Argon2id; never persist plaintext
    hashed = hash_password(user_in.password)

    new_user = User(
        email=user_in.email,
        hashed_password=hashed,
    )
    db.add(new_user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email already registered",
        ) from None
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "database error during user registration request_id=%s %s",
            current_request_id() or "-",
            database_error_context(exc),
            extra={"error_type": type(exc).__name__},
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=DATABASE_ERROR_DETAIL,
        ) from None

    db.refresh(new_user)
    return new_user


class Token(BaseModel):
    """OAuth2-compatible access-token response; contains no user secrets."""

    access_token: str = Field(
        description="Signed HS256 JWT access token.",
        examples=["eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."],
    )
    token_type: str = Field(
        default="bearer",
        description="OAuth2 token type.",
        examples=["bearer"],
    )


LOGIN_ERROR_DETAIL = "Incorrect email or password"


@app.post(
    "/auth/login",
    response_model=Token,
    tags=["Authentication"],
    summary="Log in and obtain an access token",
    description=(
        "Authenticates an email/password pair using the OAuth2 password form. "
        "`username` carries the registered email address. Unknown emails and "
        "wrong passwords return the same generic 401 to prevent account "
        "enumeration. The endpoint is limited to five requests per minute per "
        "client IP."
    ),
    response_description="A Bearer access token for the authenticated user.",
    responses={
        401: {
            "description": "The email or password is incorrect.",
            "content": {
                "application/json": {
                    "example": {"detail": LOGIN_ERROR_DETAIL},
                }
            },
            "headers": {
                "WWW-Authenticate": {
                    "description": "Authentication scheme for the failed request.",
                    "schema": {"type": "string", "example": "Bearer"},
                }
            },
        },
        422: VALIDATION_RESPONSE,
        429: {
            "description": "The per-IP login rate limit was exceeded.",
            "content": {
                "application/json": {
                    "example": {"detail": RATE_LIMIT_ERROR_DETAIL},
                }
            },
            "headers": {
                "Retry-After": {
                    "description": "Seconds to wait before retrying.",
                    "schema": {"type": "string", "example": "60"},
                }
            },
        },
        500: {
            "description": "Server authentication is not configured.",
            "content": {
                "application/json": {
                    "example": {"detail": "Authentication is not configured"},
                }
            },
        },
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/x-www-form-urlencoded": {
                    "schema": {
                        "type": "object",
                        "required": ["username", "password"],
                        "properties": {
                            "username": {
                                "type": "string",
                                "description": "Registered email address.",
                                "example": "ada@example.com",
                            },
                            "password": {
                                "type": "string",
                                "format": "password",
                                "description": "Account password.",
                                "example": "CorrectHorseBatteryStaple!",
                            },
                        },
                    },
                    "example": {
                        "username": "ada@example.com",
                        "password": "CorrectHorseBatteryStaple!",
                    },
                }
            },
        }
    },
)
@limiter.limit("5/minute")
def login(
    request: Request,
    response: Response,
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
    db: DbSession,
    secret: Annotated[str, Depends(get_jwt_secret)],
):
    """Authenticate an email/password pair and issue a Bearer access token.

    ``username`` carries the registered email address. Unknown emails and wrong
    passwords produce the same generic 401 so the endpoint cannot be used to
    enumerate accounts.

    The endpoint is limited to five requests per minute per client IP. The
    ``request`` parameter is required by SlowAPI, and ``response`` lets SlowAPI
    attach rate-limit headers to successful responses.
    """
    # Match registration's normalization so case/whitespace variants still log in.
    email = form_data.username.strip().lower()
    user = db.scalar(select(User).where(User.email == email))

    if user is None or not verify_password(
        form_data.password,
        user.hashed_password,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=LOGIN_ERROR_DETAIL,
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Existing contract: the JWT subject is the decimal string form of User.id.
    access_token = create_access_token(str(user.id), secret)
    return Token(access_token=access_token, token_type="bearer")


@app.get(
    "/auth/me",
    response_model=UserRead,
    tags=["Authentication"],
    summary="Get the authenticated user's profile",
    description=(
        "Returns the safe public profile associated with the Bearer token. "
        "No password material is exposed."
    ),
    response_description="The authenticated user's public profile.",
    responses={401: UNAUTHORIZED_RESPONSE},
)
def get_me(current_user: Annotated[User, Depends(get_current_active_user)]):
    """Return safe profile data for the authenticated user."""
    return current_user


class TaskStatus(str, Enum):
    """Task states supported by the existing binary ``completed`` field."""

    PENDING = "pending"
    COMPLETED = "completed"


TITLE_MAX_LENGTH = 120
DESCRIPTION_MAX_LENGTH = 2000


def validate_due_date(value: date | None) -> date | None:
    """Reject due dates before the server's current local date."""
    if value is not None and value < date.today():
        raise ValueError("due_date must be today or later")
    return value


class TaskCreate(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "title": "Prepare release notes",
                "description": "Summarize the v0.2.0 changes.",
                "status": "pending",
                "due_date": "2026-12-05",
                "completed": False,
            }
        }
    )

    title: str = Field(
        min_length=1,
        max_length=TITLE_MAX_LENGTH,
        description="Task title, 1-120 characters and not whitespace-only.",
        examples=["Prepare release notes"],
    )
    description: str | None = Field(
        default=None,
        max_length=DESCRIPTION_MAX_LENGTH,
        description="Optional details up to 2,000 characters.",
        examples=["Summarize the v0.2.0 changes."],
    )
    status: TaskStatus = Field(
        default=TaskStatus.PENDING,
        description="API status; kept consistent with `completed`.",
        examples=["pending"],
    )
    due_date: date | None = Field(
        default=None,
        description="Optional due date; must be today or later.",
        examples=["2026-12-05"],
    )
    completed: bool = Field(
        default=False,
        description="Completion flag; must agree with `status` when both are sent.",
        examples=[False],
    )

    @field_validator("title")
    @classmethod
    def reject_blank_title(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("title must not be empty or whitespace-only")
        return value

    @field_validator("due_date")
    @classmethod
    def validate_create_due_date(cls, value: date | None) -> date | None:
        return validate_due_date(value)

    @model_validator(mode="after")
    def reconcile_status_and_completed(self):
        """Keep the API status and the persisted boolean consistent."""
        if "status" in self.model_fields_set:
            expected_completed = self.status is TaskStatus.COMPLETED
            if (
                "completed" in self.model_fields_set
                and self.completed != expected_completed
            ):
                raise ValueError("completed must match status")
            self.completed = expected_completed
        return self


class TaskUpdate(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "title": "Prepare v0.2.0 release notes",
                "status": "completed",
                "completed": True,
            }
        }
    )

    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=TITLE_MAX_LENGTH,
        description="New title; omit to leave unchanged. Explicit null is rejected.",
        examples=["Prepare v0.2.0 release notes"],
    )
    description: str | None = Field(
        default=None,
        max_length=DESCRIPTION_MAX_LENGTH,
        description="New details; omit to leave unchanged.",
        examples=["Updated release checklist."],
    )
    status: TaskStatus | None = Field(
        default=None,
        description="New API status; omit to leave unchanged. Explicit null is rejected.",
        examples=["completed"],
    )
    due_date: date | None = Field(
        default=None,
        description="New due date; must be today or later when provided.",
        examples=["2026-12-10"],
    )
    completed: bool | None = Field(
        default=None,
        description="New completion flag; omit to leave unchanged.",
        examples=[True],
    )

    @field_validator("title")
    @classmethod
    def validate_title(cls, value):
        # Omitted fields never reach this validator, so partial updates still
        # leave them unchanged. An explicit JSON null, however, is rejected.
        if value is None:
            raise ValueError("must not be null; omit the field to leave it unchanged")
        if not value.strip():
            raise ValueError("title must not be empty or whitespace-only")
        return value

    @field_validator("status")
    @classmethod
    def reject_explicit_null_status(cls, value):
        if value is None:
            raise ValueError("must not be null; omit the field to leave it unchanged")
        return value

    @field_validator("due_date")
    @classmethod
    def validate_update_due_date(cls, value: date | None) -> date | None:
        return validate_due_date(value)

    @field_validator("completed")
    @classmethod
    def reject_explicit_null(cls, value):
        if value is None:
            raise ValueError("must not be null; omit the field to leave it unchanged")
        return value

    @model_validator(mode="after")
    def reconcile_status_and_completed(self):
        if (
            "status" in self.model_fields_set
            and "completed" in self.model_fields_set
            and self.completed != (self.status is TaskStatus.COMPLETED)
        ):
            raise ValueError("completed must match status")
        return self


class TaskRead(BaseModel):
    """Response shape for a task, including its database-generated timestamp."""

    model_config = ConfigDict(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "id": 42,
                "title": "Prepare release notes",
                "description": "Summarize the v0.2.0 changes.",
                "status": "pending",
                "completed": False,
                "due_date": "2026-12-05",
                "created_at": "2026-11-28T10:15:00Z",
            }
        },
    )

    id: int = Field(description="Stable task ID.", examples=[42])
    title: str = Field(
        description="Task title.",
        examples=["Prepare release notes"],
    )
    description: str | None = Field(
        description="Optional task details.",
        examples=["Summarize the v0.2.0 changes."],
    )
    status: TaskStatus = Field(
        description="Derived API status.",
        examples=["pending"],
    )
    completed: bool = Field(
        description="Persisted completion flag.",
        examples=[False],
    )
    due_date: date | None = Field(
        description="Optional due date.",
        examples=["2026-12-05"],
    )
    created_at: datetime = Field(
        description="Database-generated creation timestamp.",
        examples=["2026-11-28T10:15:00Z"],
    )


COMMENT_BODY_MAX_LENGTH = 2000


class CommentCreate(BaseModel):
    """Comment input; ownership and the parent task come from auth and the URL."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {"body": "Confirmed on staging; looks good to ship."}
        }
    )

    body: str = Field(
        min_length=1,
        max_length=COMMENT_BODY_MAX_LENGTH,
        description="Comment text, 1-2,000 characters and not whitespace-only.",
        examples=["Confirmed on staging; looks good to ship."],
    )

    @field_validator("body")
    @classmethod
    def reject_blank_body(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("body must not be empty or whitespace-only")
        return value


class CommentRead(BaseModel):
    """Safe public representation of a comment."""

    model_config = ConfigDict(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "id": 7,
                "task_id": 42,
                "author_id": 1,
                "body": "Confirmed on staging; looks good to ship.",
                "created_at": "2026-11-28T10:20:00Z",
            }
        },
    )

    id: int = Field(description="Stable comment ID.", examples=[7])
    task_id: int = Field(description="Parent task ID.", examples=[42])
    author_id: int = Field(description="Author user ID.", examples=[1])
    body: str = Field(
        description="Comment text.",
        examples=["Confirmed on staging; looks good to ship."],
    )
    created_at: datetime = Field(
        description="Database-generated creation timestamp.",
        examples=["2026-11-28T10:20:00Z"],
    )


def get_owned_task(
    db: Session,
    task_id: int,
    current_user: User,
    *,
    include_deleted: bool = False,
) -> Task:
    """Return a task only when it belongs to ``current_user``.

    A missing task keeps the existing 404 behavior. An existing task owned by
    someone else returns 403 without exposing its contents or owner details.
    Soft-deleted tasks are treated as missing unless ``include_deleted`` is set,
    which restore uses so it can find the owner's deleted task.
    """
    task = db.get(Task, task_id)
    if task is None or (task.deleted_at is not None and not include_deleted):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found",
        )
    if task.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=OWNERSHIP_ERROR_DETAIL,
        )
    return task


SortField = Literal["id", "title", "completed"]
SortOrder = Literal["asc", "desc"]

DEFAULT_PAGE_LIMIT = 20
MAX_PAGE_LIMIT = 100

# Explicit whitelist: clients choose a name, never a SQL expression.
SORT_COLUMNS = {
    "id": Task.id,
    "title": Task.title,
    "completed": Task.completed,
}


def escape_like_pattern(value: str) -> str:
    """Treat LIKE wildcards in user input as literal characters."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@app.get(
    "/tasks",
    response_model=list[TaskRead],
    tags=["Tasks"],
    summary="List, filter, search, sort, and paginate owned tasks",
    description=(
        "Returns only tasks owned by the authenticated user, excluding "
        "soft-deleted tasks. Filters, case-insensitive title search, sorting, "
        "counting, and pagination all run in the database. Pagination metadata "
        "is returned in `X-Total-Count`, `X-Limit`, and `X-Offset` headers."
    ),
    response_description="The requested page of owned tasks.",
    responses={
        200: {
            "description": "Owned tasks matching the filters and page window.",
            "content": {
                "application/json": {
                    "schema": {
                        "type": "array",
                        "items": {"$ref": "#/components/schemas/TaskRead"},
                    },
                    "example": [
                        {
                            "id": 42,
                            "title": "Prepare release notes",
                            "description": "Summarize the v0.2.0 changes.",
                            "status": "pending",
                            "completed": False,
                            "due_date": "2026-12-05",
                            "created_at": "2026-11-28T10:15:00Z",
                        }
                    ],
                }
            },
            "headers": {
                "X-Total-Count": {
                    "description": "Filtered task count before limit/offset.",
                    "schema": {"type": "integer"},
                },
                "X-Limit": {
                    "description": "Maximum tasks in this response.",
                    "schema": {"type": "integer"},
                },
                "X-Offset": {
                    "description": "Number of matching tasks skipped.",
                    "schema": {"type": "integer"},
                },
            },
        },
        401: UNAUTHORIZED_RESPONSE,
        422: VALIDATION_RESPONSE,
        500: DATABASE_ERROR_RESPONSE,
    },
)
def get_tasks(
    db: DbSession,
    current_user: CurrentUser,
    response: Response,
    completed: Annotated[
        bool | None,
        Query(description="Filter by completion state; omit for all tasks."),
    ] = None,
    search: Annotated[
        str | None,
        Query(
            min_length=1,
            max_length=100,
            description="Case-insensitive title substring; wildcards are literal.",
        ),
    ] = None,
    sort_by: Annotated[
        SortField,
        Query(description="Column to sort by."),
    ] = "id",
    sort_order: Annotated[
        SortOrder,
        Query(description="Sort direction; ties are broken by ascending ID."),
    ] = "asc",
    limit: Annotated[
        int,
        Query(
            ge=1,
            le=MAX_PAGE_LIMIT,
            description="Page size (1-100).",
        ),
    ] = DEFAULT_PAGE_LIMIT,
    offset: Annotated[
        int,
        Query(ge=0, description="Number of matching tasks to skip."),
    ] = 0,
):
    # Ownership is part of every query, including the count, so users can never
    # observe another user's tasks through listing, search, or pagination.
    # Soft-deleted tasks are excluded before every other filter is applied.
    filters = [
        Task.user_id == current_user.id,
        Task.deleted_at.is_(None),
    ]

    # Filter in SQL; False must still apply, so compare explicitly to None.
    if completed is not None:
        filters.append(Task.completed == completed)

    if search is not None:
        pattern = f"%{escape_like_pattern(search)}%"
        filters.append(Task.title.ilike(pattern, escape="\\"))

    # Count using the same filters as the page query, before limit/offset.
    total = db.scalar(select(func.count()).select_from(Task).where(*filters)) or 0

    statement = select(Task).where(*filters)

    sort_column = SORT_COLUMNS[sort_by]
    if sort_order == "asc":
        statement = statement.order_by(sort_column.asc())
    else:
        statement = statement.order_by(sort_column.desc())

    # Ties get a stable, predictable order without changing the requested sort.
    if sort_by != "id":
        statement = statement.order_by(Task.id.asc())

    # Pagination belongs to the database query, never to Python slicing.
    statement = statement.offset(offset).limit(limit)

    tasks = db.scalars(statement).all()

    response.headers["X-Total-Count"] = str(total)
    response.headers["X-Limit"] = str(limit)
    response.headers["X-Offset"] = str(offset)
    return tasks


@app.post(
    "/tasks",
    response_model=TaskRead,
    status_code=201,
    tags=["Tasks"],
    summary="Create a task",
    description=(
        "Creates a task owned by the authenticated user. Ownership always comes "
        "from the verified JWT, never the request body. Status and `completed` "
        "must agree when both are supplied."
    ),
    response_description="The newly created task.",
    responses={
        401: UNAUTHORIZED_RESPONSE,
        422: VALIDATION_RESPONSE,
        500: DATABASE_ERROR_RESPONSE,
    },
)
def create_task(task: TaskCreate, db: DbSession, current_user: CurrentUser):
    # Ownership always comes from the verified token, never the request body.
    new_task = Task(
        title=task.title,
        description=task.description,
        completed=task.completed,
        due_date=task.due_date,
        user_id=current_user.id,
    )
    db.add(new_task)
    commit_changes(db)
    db.refresh(new_task)
    return new_task


@app.get(
    "/tasks/{task_id}",
    response_model=TaskRead,
    tags=["Tasks"],
    summary="Get one owned task",
    description=(
        "Returns a single active task when it belongs to the authenticated user. "
        "Soft-deleted tasks are treated as missing."
    ),
    response_description="The requested owned task.",
    responses={
        401: UNAUTHORIZED_RESPONSE,
        403: FORBIDDEN_RESPONSE,
        404: NOT_FOUND_RESPONSE,
        422: VALIDATION_RESPONSE,
        500: DATABASE_ERROR_RESPONSE,
    },
)
def get_task(task_id: int, db: DbSession, current_user: CurrentUser):
    return get_owned_task(db, task_id, current_user)


@app.patch(
    "/tasks/{task_id}",
    response_model=TaskRead,
    tags=["Tasks"],
    summary="Partially update an owned task",
    description=(
        "Updates only the supplied fields on an active task owned by the "
        "authenticated user. Omitted fields are unchanged; explicit JSON null "
        "is rejected for non-nullable fields. Ownership cannot be changed."
    ),
    response_description="The updated task.",
    responses={
        401: UNAUTHORIZED_RESPONSE,
        403: FORBIDDEN_RESPONSE,
        404: NOT_FOUND_RESPONSE,
        422: VALIDATION_RESPONSE,
        500: DATABASE_ERROR_RESPONSE,
    },
)
def update_task(
    task_id: int,
    update: TaskUpdate,
    db: DbSession,
    current_user: CurrentUser,
):
    task = get_owned_task(db, task_id, current_user)

    # Keep omitted fields unchanged during a partial update. TaskUpdate only
    # exposes task-owned fields, so user_id can never be changed by a request.
    changes = update.model_dump(exclude_unset=True)
    status_value = changes.pop("status", None)
    if status_value is not None:
        changes["completed"] = status_value is TaskStatus.COMPLETED
    for field, value in changes.items():
        setattr(task, field, value)

    commit_changes(db)
    db.refresh(task)
    return task


@app.delete(
    "/tasks/{task_id}",
    status_code=204,
    tags=["Tasks"],
    summary="Soft-delete an owned task",
    description=(
        "Marks an active task owned by the authenticated user as deleted by "
        "setting `deleted_at`. The row is retained so restore is possible. "
        "Repeating the delete returns 404 and does not overwrite the timestamp."
    ),
    response_description="The task was soft-deleted; the response has no body.",
    responses={
        401: UNAUTHORIZED_RESPONSE,
        403: FORBIDDEN_RESPONSE,
        404: NOT_FOUND_RESPONSE,
        422: VALIDATION_RESPONSE,
        500: DATABASE_ERROR_RESPONSE,
    },
)
def delete_task(task_id: int, db: DbSession, current_user: CurrentUser):
    """Soft-delete an owned, active task.

    The row is kept and ``deleted_at`` records when it was removed from the
    active set. A repeated delete finds no active task and keeps the original
    404 response, so the first deletion timestamp is never overwritten.
    """
    task = get_owned_task(db, task_id, current_user)
    task.deleted_at = datetime.now(timezone.utc)
    commit_changes(db)


@app.post(
    "/tasks/{task_id}/restore",
    response_model=TaskRead,
    tags=["Tasks"],
    summary="Restore a soft-deleted owned task",
    description=(
        "Clears `deleted_at` on a task owned by the authenticated user. Restore "
        "is idempotent: an already-active task is returned unchanged. Another "
        "user's task returns 403; an unknown ID returns 404."
    ),
    response_description="The restored or already-active task.",
    responses={
        401: UNAUTHORIZED_RESPONSE,
        403: FORBIDDEN_RESPONSE,
        404: NOT_FOUND_RESPONSE,
        422: VALIDATION_RESPONSE,
        500: DATABASE_ERROR_RESPONSE,
    },
)
def restore_task(task_id: int, db: DbSession, current_user: CurrentUser):
    """Restore an owned, soft-deleted task by clearing ``deleted_at``.

    Restore is idempotent: restoring a task that is already active returns it
    unchanged. A task owned by another user follows the existing 403 ownership
    response, while a task that never existed returns 404.
    """
    task = get_owned_task(db, task_id, current_user, include_deleted=True)
    if task.deleted_at is not None:
        task.deleted_at = None
        commit_changes(db)
        db.refresh(task)
    return task


@app.post(
    "/tasks/{task_id}/comments",
    response_model=CommentRead,
    status_code=status.HTTP_201_CREATED,
    tags=["Comments"],
    summary="Add a comment to an owned task",
    description=(
        "Creates a comment on an active task owned by the authenticated user. "
        "The author always comes from the JWT; task access checks reject "
        "missing or deleted tasks with 404 and other users' tasks with 403."
    ),
    response_description="The newly created comment.",
    responses={
        401: UNAUTHORIZED_RESPONSE,
        403: FORBIDDEN_RESPONSE,
        404: NOT_FOUND_RESPONSE,
        422: VALIDATION_RESPONSE,
        500: DATABASE_ERROR_RESPONSE,
    },
)
def create_comment(
    task_id: int,
    comment: CommentCreate,
    db: DbSession,
    current_user: CurrentUser,
):
    """Add a comment to an active task owned by the authenticated user."""
    # Reuse task access control: missing/deleted tasks are 404, other owners 403.
    task = get_owned_task(db, task_id, current_user)

    new_comment = Comment(
        task_id=task.id,
        author_id=current_user.id,
        body=comment.body,
    )
    db.add(new_comment)
    commit_changes(db)
    db.refresh(new_comment)
    return new_comment


@app.get(
    "/tasks/{task_id}/comments",
    response_model=list[CommentRead],
    tags=["Comments"],
    summary="List an owned task's comments",
    description=(
        "Returns comments for an active task owned by the authenticated user, "
        "newest first, with offset pagination. Pagination metadata is returned "
        "in `X-Total-Count`, `X-Limit`, and `X-Offset` headers."
    ),
    response_description="The requested page of comments, newest first.",
    responses={
        200: {
            "description": "Comments for the owned task, newest first.",
            "content": {
                "application/json": {
                    "schema": {
                        "type": "array",
                        "items": {"$ref": "#/components/schemas/CommentRead"},
                    },
                    "example": [
                        {
                            "id": 7,
                            "task_id": 42,
                            "author_id": 1,
                            "body": "Confirmed on staging; looks good to ship.",
                            "created_at": "2026-11-28T10:20:00Z",
                        }
                    ],
                }
            },
            "headers": {
                "X-Total-Count": {
                    "description": "Total comments on the task before limit/offset.",
                    "schema": {"type": "integer"},
                },
                "X-Limit": {
                    "description": "Maximum comments in this response.",
                    "schema": {"type": "integer"},
                },
                "X-Offset": {
                    "description": "Number of comments skipped.",
                    "schema": {"type": "integer"},
                },
            },
        },
        401: UNAUTHORIZED_RESPONSE,
        403: FORBIDDEN_RESPONSE,
        404: NOT_FOUND_RESPONSE,
        422: VALIDATION_RESPONSE,
        500: DATABASE_ERROR_RESPONSE,
    },
)
def get_task_comments(
    task_id: int,
    db: DbSession,
    current_user: CurrentUser,
    response: Response,
    limit: Annotated[
        int,
        Query(
            ge=1,
            le=MAX_PAGE_LIMIT,
            description="Page size (1-100).",
        ),
    ] = DEFAULT_PAGE_LIMIT,
    offset: Annotated[
        int,
        Query(ge=0, description="Number of comments to skip."),
    ] = 0,
):
    """List an active task's comments, newest first, using offset pagination."""
    task = get_owned_task(db, task_id, current_user)

    filters = [Comment.task_id == task.id]
    total = db.scalar(
        select(func.count()).select_from(Comment).where(*filters)
    ) or 0

    statement = (
        select(Comment)
        .where(*filters)
        .order_by(Comment.created_at.desc(), Comment.id.desc())
        .offset(offset)
        .limit(limit)
    )
    comments = db.scalars(statement).all()

    response.headers["X-Total-Count"] = str(total)
    response.headers["X-Limit"] = str(limit)
    response.headers["X-Offset"] = str(offset)
    return comments


AI_PROMPT_MAX_LENGTH = 2000

AI_NOT_CONFIGURED_RESPONSE = {
    "description": "The server has no Gemini API key configured.",
    "content": {
        "application/json": {
            "example": {"detail": "AI service is not configured"},
        }
    },
}
AI_UNAVAILABLE_RESPONSE = {
    "description": (
        "The AI provider could not be reached, rejected its credentials, or "
        "returned an error or unusable response."
    ),
    "content": {
        "application/json": {
            "example": {"detail": "AI service unavailable"},
        }
    },
}
AI_TIMEOUT_RESPONSE = {
    "description": "The AI provider did not answer within the request timeout.",
    "content": {
        "application/json": {
            "example": {"detail": "AI service timed out"},
        }
    },
}
AI_RATE_LIMIT_RESPONSE = {
    "description": "The AI provider's own rate limit rejected the request.",
    "content": {
        "application/json": {
            "example": {"detail": "AI service rate limit exceeded"},
        }
    },
}


class AskRequest(BaseModel):
    """Untrusted user input for the project assistant."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "prompt": "Suggest a three-step plan for finishing a release checklist."
            }
        }
    )

    prompt: str = Field(
        min_length=1,
        max_length=AI_PROMPT_MAX_LENGTH,
        description=(
            "Project-planning question, 1-2000 characters after trimming. It is "
            "sent as model input, never as application instructions."
        ),
        examples=["Suggest a three-step plan for finishing a release checklist."],
    )

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank prompts."""
        value = value.strip()
        if not value:
            raise ValueError("prompt must not be empty or whitespace-only")
        return value


@app.post(
    "/ai/ask",
    response_model=AIAnswer,
    tags=["AI"],
    summary="Ask the TaskFlow project assistant",
    description=(
        "Sends an authenticated, length-limited project-planning question to the "
        "configured LLM provider and returns a validated structured document: "
        "Markdown ``answer`` text, the real ``source_refs`` used (empty when "
        "there are none), and a short ``uncertainty`` note. Application "
        "instructions are sent separately from user input. Prompts, answers, API "
        "keys, and raw provider responses are never logged or returned. A Bearer "
        "token is required so anonymous callers cannot spend provider credits."
    ),
    response_description=(
        "The assistant's Markdown answer, its real sources, and any uncertainty."
    ),
    responses={
        401: UNAUTHORIZED_RESPONSE,
        422: VALIDATION_RESPONSE,
        429: AI_RATE_LIMIT_RESPONSE,
        502: AI_UNAVAILABLE_RESPONSE,
        503: AI_NOT_CONFIGURED_RESPONSE,
        504: AI_TIMEOUT_RESPONSE,
    },
)
async def ask_ai(
    ask: AskRequest,
    current_user: CurrentUser,
    ai_service: Annotated[AIService, Depends(get_ai_service)],
) -> AIAnswer:
    """Answer one project-planning question through the AI service.

    Authentication is required to prevent anonymous provider spend. Untrusted
    input is screened before the provider is reached, and rejected requests never
    spend provider credits. The service parses and validates the provider's
    structured output with Pydantic before returning it, and the route maps safe
    domain errors to ordinary ``{"detail": ...}`` responses without forwarding
    provider messages or exception text.
    """
    guard = evaluate_input(ask.prompt)
    if guard.status is GuardrailStatus.REJECTED:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=guard.reason,
        )
    try:
        return await ai_service.ask(guard.text)
    except AIServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.public_detail,
        ) from None


class DocumentIngestResponse(BaseModel):
    """A queued or already-running document ingestion job."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "document_id": "4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c",
                "job_id": "8b1d6c0e4f2a4c8e9d7b3a1f6e5c2d0b",
                "status": "pending",
                "error": None,
            }
        }
    )

    document_id: str = Field(
        description="Persisted document identifier.",
        examples=["4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c"],
    )
    job_id: str = Field(
        description="Unique identifier for this ingestion attempt.",
        examples=["8b1d6c0e4f2a4c8e9d7b3a1f6e5c2d0b"],
    )
    status: Literal["pending", "processing", "completed", "ingest_failed"] = Field(
        description=(
            "Current ingestion state. A new request starts as ``pending``; a "
            "duplicate request returns the active job's current state."
        ),
        examples=["pending"],
    )
    error: str | None = Field(
        default=None,
        description=(
            "Safe failure message for ``ingest_failed`` jobs. Never contains "
            "stack traces, provider messages, or credentials."
        ),
    )


@app.post(
    "/documents/{document_id}/ingest",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Documents"],
    summary="Queue document ingestion",
    description=(
        "Queues the authenticated owner's persisted document for background "
        "extraction, chunking, embedding, and storage. Returns immediately with "
        "a unique job identifier and the initial ``pending`` state. Only the "
        "document's owner may start ingestion. A request made while a job is "
        "already pending or processing returns that same job instead of "
        "starting a duplicate; terminal jobs may be retried idempotently. "
        "Failures are recorded on the document with a safe message."
    ),
    response_description=(
        "The document ID, ingestion job ID, current state, and any safe error."
    ),
    responses={
        401: UNAUTHORIZED_RESPONSE,
        403: DOCUMENT_FORBIDDEN_RESPONSE,
        404: DOCUMENT_NOT_FOUND_RESPONSE,
    },
)
async def ingest_document(
    document_id: str,
    background_tasks: BackgroundTasks,
    db: DbSession,
    current_user: CurrentUser,
    embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service)],
) -> DocumentIngestResponse:
    """Claim and queue one background ingestion job for an owned document."""
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )
    if document.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=DOCUMENT_OWNERSHIP_ERROR_DETAIL,
        )

    # A queued or running job is returned as-is. This is the fast path; the
    # conditional UPDATE below is the authoritative race-safe claim.
    if (
        document.ingest_job_id
        and document.ingest_status in ACTIVE_INGEST_STATUSES
    ):
        return _ingest_response(document)

    job_id = uuid.uuid4().hex
    claimed = db.execute(
        update(Document)
        .where(
            Document.id == document_id,
            Document.user_id == current_user.id,
            or_(
                Document.ingest_job_id.is_(None),
                Document.ingest_status.notin_(ACTIVE_INGEST_STATUSES),
            ),
        )
        .values(
            ingest_job_id=job_id,
            ingest_status=INGEST_STATUS_PENDING,
            ingest_error=None,
        )
    )

    if claimed.rowcount != 1:
        # Another request claimed the document between the read and the update.
        db.rollback()
        current = db.get(Document, document_id)
        if current is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found",
            )
        if current.user_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=DOCUMENT_OWNERSHIP_ERROR_DETAIL,
            )
        if current.ingest_job_id:
            return _ingest_response(current)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document ingestion is already in progress",
        )

    commit_changes(db)
    background_tasks.add_task(
        run_ingestion_job,
        document_id=document_id,
        job_id=job_id,
        bind=db.get_bind(),
        embedding_service=embedding_service,
    )
    return DocumentIngestResponse(
        document_id=document_id,
        job_id=job_id,
        status=INGEST_STATUS_PENDING,
    )


def _ingest_response(document: Document) -> DocumentIngestResponse:
    """Build the safe response for an existing document ingestion state."""
    return DocumentIngestResponse(
        document_id=document.id,
        job_id=document.ingest_job_id or "",
        status=document.ingest_status,
        error=document.ingest_error,
    )


class DocumentUploadResponse(BaseModel):
    """Metadata plus normalized text for an accepted upload."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c",
                "filename": "release-notes.md",
                "format": "md",
                "status": "uploaded",
                "extraction_status": "success",
                "size_bytes": 128,
                "page_count": None,
                "warnings": [],
                "text": "# Release notes\n\n- First item\n- Second item",
            }
        }
    )

    id: str = Field(
        description="Generated identifier for the persisted document.",
        examples=["4f2c1f7a9b6d4e0f8a3c2d1e0f9a8b7c"],
    )
    filename: str = Field(
        description="Safe display name derived from the uploaded filename.",
        examples=["release-notes.md"],
    )
    format: Literal["txt", "md", "pdf"] = Field(
        description="Detected document format.",
        examples=["md"],
    )
    status: Literal["uploaded"] = Field(
        description="Upload status. Extraction success is reported separately.",
        examples=["uploaded"],
    )
    extraction_status: Literal["success", "partial"] = Field(
        description=(
            "Whether every page contained text. ``partial`` means at least one "
            "page had no extractable text."
        ),
        examples=["success"],
    )
    size_bytes: int = Field(
        ge=0,
        description="Number of bytes received.",
        examples=[128],
    )
    page_count: int | None = Field(
        default=None,
        ge=1,
        description="PDF page count, or null for text and Markdown.",
        examples=[None],
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Non-fatal extraction warnings, such as pages needing OCR.",
    )
    text: str = Field(
        description=(
            "Normalized extracted text. Untrusted content is returned as plain "
            "JSON only to the authenticated uploader and stored for ingestion."
        ),
        examples=["# Release notes\n\n- First item\n- Second item"],
    )


UPLOAD_BAD_REQUEST_RESPONSE = {
    "description": "The upload has no file part or zero bytes.",
    "content": {
        "application/json": {
            "example": {"detail": "The uploaded file is empty."},
        }
    },
}
UPLOAD_TOO_LARGE_RESPONSE = {
    "description": "The upload exceeds the configured size limit.",
    "content": {
        "application/json": {
            "example": {"detail": "File exceeds the 5242880-byte upload limit."},
        }
    },
}
UPLOAD_UNSUPPORTED_RESPONSE = {
    "description": "The extension or declared media type is not supported.",
    "content": {
        "application/json": {
            "example": {
                "detail": "Unsupported file type. Allowed extensions: "
                ".txt, .md, .pdf."
            },
        }
    },
}
UPLOAD_INVALID_CONTENT_RESPONSE = {
    "description": (
        "The content does not match its format or has no extractable text. "
        "Scanned PDFs require OCR, which is not supported."
    ),
    "content": {
        "application/json": {
            "example": {
                "detail": "The uploaded file is not a valid PDF.",
            },
        }
    },
}


@app.post(
    "/documents/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_200_OK,
    tags=["Documents"],
    summary="Upload and validate a document",
    description=(
        "Accepts one authenticated multipart upload with an extension of "
        "`.txt`, `.md`, or `.pdf`. Filenames and declared media types are "
        "untrusted: the filename is reduced to a safe display name, never used "
        "as a path, and the extension must agree with the media type and actual "
        "content. The file is read in bounded chunks, validated with the existing "
        "extraction utility, normalized, and persisted with its owner in a "
        "pending ingestion state. The normalized text is returned to the "
        "authenticated uploader. Scanned PDFs require OCR and are rejected."
    ),
    response_description=(
        "Safe upload metadata, the extraction outcome, and normalized text. "
        "Internal paths are never returned."
    ),
    responses={
        400: UPLOAD_BAD_REQUEST_RESPONSE,
        401: UNAUTHORIZED_RESPONSE,
        413: UPLOAD_TOO_LARGE_RESPONSE,
        415: UPLOAD_UNSUPPORTED_RESPONSE,
        422: UPLOAD_INVALID_CONTENT_RESPONSE,
    },
)
async def upload_document(
    current_user: CurrentUser,
    db: DbSession,
    file: Annotated[
        UploadFile | None,
        File(description="Document to validate: .txt, .md, or .pdf."),
    ] = None,
) -> DocumentUploadResponse:
    """Validate and persist one document upload for later ingestion.

    A missing file part returns a clear 400 instead of relying on multipart
    parsing details. Expected validation failures become safe ``{"detail": ...}``
    responses; exception text and temporary paths are never forwarded.
    """
    if file is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No file was uploaded.",
        )

    try:
        upload: DocumentUpload = await process_upload(file)
    except DocumentUploadError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.detail,
        ) from None
    finally:
        await file.close()

    document = Document(
        id=upload.id,
        user_id=current_user.id,
        filename=upload.filename,
        content_hash=content_hash(upload.text),
        text=upload.text,
        ingest_status=INGEST_STATUS_PENDING,
        ingest_error=None,
        ingest_job_id=None,
    )
    db.add(document)
    commit_changes(db)

    return DocumentUploadResponse(
        id=upload.id,
        filename=upload.filename,
        format=upload.format.value,
        status=upload.status,
        extraction_status=upload.extraction_status,
        size_bytes=upload.size_bytes,
        page_count=upload.page_count,
        warnings=list(upload.warnings),
        text=upload.text,
    )
