"""Safe request-correlation and logging helpers for TaskFlow.

The helpers in this module are deliberately dependency-free. They provide a
request ID that is safe to echo, redaction for exception text that might contain
credentials, and compact database error context that avoids SQL parameters.
"""

from __future__ import annotations

import logging
import os
import re
import traceback
import uuid
from contextvars import ContextVar, Token
from typing import Any

REQUEST_ID_HEADER = "X-Request-ID"
LOG_LEVEL_ENV_VAR = "TASKFLOW_LOG_LEVEL"
APP_LOGGER_NAME = "taskflow"

_MAX_REQUEST_ID_LENGTH = 128
_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_JWT_PATTERN = re.compile(
    r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"
)
_BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_URL_CREDENTIALS_PATTERN = re.compile(
    r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)(?P<credentials>[^/\s@]+)@"
)
_KEY_VALUE_SECRET_PATTERN = re.compile(
    r"(?i)\b(password|passwd|secret|token|api[_-]?key|authorization)\b"
    r"(\s*[=:]\s*)"
    r"(?!(?:Bearer|Basic)\b)"
    r"([^\s,;&]+)"
)

_request_id: ContextVar[str | None] = ContextVar("taskflow_request_id", default=None)


def get_logger() -> logging.Logger:
    """Return the application logger used for request and error events."""
    return logging.getLogger(APP_LOGGER_NAME)


def configure_logging() -> logging.Logger:
    """Apply the application log level without replacing host logging config.

    Uvicorn installs handlers for its own loggers, not the root logger. When no
    root handler exists, add one to the application logger so request records
    are visible. When a host already configured logging (including pytest),
    leave its handlers alone.
    """
    logger = get_logger()
    level_name = os.getenv(LOG_LEVEL_ENV_VAR, "INFO").upper()
    level = getattr(logging, level_name, None)
    if not isinstance(level, int):
        level = logging.INFO
    logger.setLevel(level)

    if not logging.getLogger().handlers and not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        logger.addHandler(handler)
    return logger


def current_request_id() -> str | None:
    """Return the request ID bound to the current request context, if any."""
    return _request_id.get()


def set_request_id(value: str) -> Token[str | None]:
    """Bind a request ID for the current async context."""
    return _request_id.set(value)


def reset_request_id(token: Token[str | None]) -> None:
    """Restore the previous request ID after a request finishes."""
    _request_id.reset(token)


def resolve_request_id(candidate: str | None) -> str:
    """Accept a safe caller-supplied ID or generate a new correlation ID.

    Only short values made of letters, digits, dots, underscores, and hyphens
    are echoed. Anything else (including whitespace or control characters) is
    replaced so client input cannot forge log lines or produce unbounded logs.
    """
    if (
        candidate
        and len(candidate) <= _MAX_REQUEST_ID_LENGTH
        and _REQUEST_ID_PATTERN.fullmatch(candidate)
    ):
        return candidate
    return uuid.uuid4().hex


def redact_secrets(value: str) -> str:
    """Redact common credential shapes from diagnostic text.

    This is a defense-in-depth helper for log messages: request logs never
    include headers or bodies, and database errors avoid raw SQL parameters.
    """
    if not value:
        return value

    redacted = _JWT_PATTERN.sub("[REDACTED_JWT]", value)
    redacted = _BEARER_PATTERN.sub("Bearer [REDACTED]", redacted)
    redacted = _URL_CREDENTIALS_PATTERN.sub(
        lambda match: f"{match.group('scheme')}[REDACTED]@",
        redacted,
    )
    redacted = _KEY_VALUE_SECRET_PATTERN.sub(
        lambda match: f"{match.group(1)}{match.group(2)}[REDACTED]",
        redacted,
    )
    return redacted


def sanitize_log_value(value: str, max_length: int = 500) -> str:
    """Escape control characters and bound one log field.

    Paths and exception messages can contain client-controlled newlines, which
    would otherwise allow log-line forgery.
    """
    sanitized = "".join(
        character
        if character.isprintable()
        else f"\\x{ord(character):02x}"
        for character in value
    )
    if len(sanitized) > max_length:
        sanitized = f"{sanitized[: max_length - 3]}..."
    return sanitized


def safe_exception_summary(exc: BaseException, max_length: int = 300) -> str:
    """Return a bounded, redacted one-line description of an exception."""
    return sanitize_log_value(
        redact_secrets(f"{type(exc).__name__}: {exc}"),
        max_length=max_length,
    )


def safe_exception_traceback(exc: BaseException, max_length: int = 4000) -> str:
    """Return a bounded, redacted, single-line traceback for operators.

    Stack frames remain useful for diagnosis. Escaping newlines keeps each log
    record on one line, and redaction covers exception messages that can include
    connection strings or other credentials.
    """
    frames = "".join(traceback.format_tb(exc.__traceback__))
    return sanitize_log_value(
        redact_secrets(f"{frames}{type(exc).__name__}: {exc}"),
        max_length=max_length,
    )


def database_error_context(exc: BaseException) -> str:
    """Return useful database error metadata without SQL or bound parameters."""
    parts = [f"error_type={type(exc).__name__}"]
    original = getattr(exc, "orig", None)

    for attribute in ("pgcode", "sqlstate", "sqlite_errorname"):
        value = getattr(original, attribute, None) or getattr(exc, attribute, None)
        if value:
            parts.append(f"{attribute}={value}")

    diagnostic = getattr(original, "diag", None)
    constraint = getattr(diagnostic, "constraint_name", None)
    if constraint:
        parts.append(f"constraint={constraint}")

    return sanitize_log_value(" ".join(parts))


def request_log_fields(
    request: Any,
    *,
    status_code: int,
    duration_ms: float,
    request_id: str,
) -> dict[str, Any]:
    """Build structured fields for one completed request.

    Headers, cookies, query strings, and bodies are intentionally excluded.
    The path is escaped and redacted in case it contains control characters or
    a credential-shaped value.
    """
    return {
        "method": sanitize_log_value(str(request.method), max_length=32),
        "path": safe_request_path(request),
        "status_code": status_code,
        "duration_ms": round(duration_ms, 2),
        "request_id": request_id,
    }


def safe_request_path(request: Any) -> str:
    """Return a bounded, escaped, credential-redacted path for logs."""
    return sanitize_log_value(
        redact_secrets(str(request.url.path)),
        max_length=2048,
    )
