"""Focused tests for request logging, correlation IDs, and safe errors."""

import logging
import re
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError, OperationalError

import main
from database import get_db
from deps import JWT_SECRET_ENV_VAR
from observability import (
    APP_LOGGER_NAME,
    LOG_LEVEL_ENV_VAR,
    REQUEST_ID_HEADER,
    configure_logging,
    database_error_context,
    get_logger,
    redact_secrets,
    request_log_fields,
    resolve_request_id,
    safe_exception_summary,
    sanitize_log_value,
)

TEST_SECRET = (
    "test-only-observability-secret-never-use-in-production-"
    "with-enough-length-for-hs256-tests"
)


@pytest.fixture(autouse=True)
def capture_application_logs(caplog):
    """Capture INFO-level records from the application logger."""
    caplog.set_level(logging.INFO, logger=APP_LOGGER_NAME)
    return caplog


@pytest.fixture(autouse=True)
def configure_jwt_secret(monkeypatch):
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, TEST_SECRET)


@contextmanager
def make_client(*, raise_server_exceptions=True):
    """Build a TestClient with a controllable database dependency."""
    session = MagicMock()
    session.scalar.return_value = None

    def override_get_db():
        yield session

    main.app.dependency_overrides[get_db] = override_get_db
    client = TestClient(
        main.app,
        raise_server_exceptions=raise_server_exceptions,
    )
    try:
        yield client
    finally:
        client.close()
        main.app.dependency_overrides.pop(get_db, None)


def completion_record(caplog):
    """Return the single request.completed record from the captured logs."""
    records = [
        record
        for record in caplog.records
        if record.getMessage().startswith("request.completed")
    ]
    assert len(records) == 1
    return records[0]


def test_successful_request_is_logged_with_safe_structured_fields(caplog):
    with make_client() as client:
        response = client.get("/health")

    assert response.status_code == 200
    record = completion_record(caplog)
    message = record.getMessage()

    assert "method=GET" in message
    assert "path=/health" in message
    assert "status=200" in message
    assert re.search(r"duration_ms=\d+(\.\d+)?", message)
    assert f"request_id={response.headers[REQUEST_ID_HEADER]}" in message
    assert record.method == "GET"
    assert record.path == "/health"
    assert record.status_code == 200
    assert isinstance(record.duration_ms, float)
    assert record.request_id == response.headers[REQUEST_ID_HEADER]


def test_safe_request_id_header_is_echoed_and_logged(caplog):
    with make_client() as client:
        response = client.get(
            "/health",
            headers={REQUEST_ID_HEADER: "client-request-123"},
        )

    assert response.status_code == 200
    assert response.headers[REQUEST_ID_HEADER] == "client-request-123"
    assert "request_id=client-request-123" in completion_record(caplog).getMessage()


def test_invalid_request_id_is_replaced_with_a_generated_value(caplog):
    with make_client() as client:
        response = client.get(
            "/health",
            headers={REQUEST_ID_HEADER: "bad request id"},
        )

    request_id = response.headers[REQUEST_ID_HEADER]
    assert re.fullmatch(r"[0-9a-f]{32}", request_id)
    assert "bad request id" not in caplog.text
    assert f"request_id={request_id}" in completion_record(caplog).getMessage()


def test_sensitive_headers_and_query_strings_are_not_logged(caplog):
    secrets = {
        "Authorization": "Bearer log-secret-token-123",
        "Cookie": "session=log-secret-cookie-456",
        "X-Api-Key": "log-secret-api-key-789",
    }

    with make_client() as client:
        response = client.get(
            "/health?token=log-secret-query-999",
            headers=secrets,
        )

    assert response.status_code == 200
    for value in secrets.values():
        token = value.split("=", 1)[-1].split(" ", 1)[-1]
        assert token not in caplog.text
    assert "log-secret-query-999" not in caplog.text
    assert "token=log-secret" not in caplog.text


def test_login_form_password_is_not_logged(caplog):
    password = "NeverLogThisPassword123!"

    with make_client() as client:
        response = client.post(
            "/auth/login",
            data={"username": "nobody@example.com", "password": password},
        )

    assert response.status_code == 401
    assert password not in caplog.text
    assert "username=" not in caplog.text


def test_unexpected_exception_returns_safe_json_and_redacted_log(caplog):
    secret = "topsecret-db-password"

    def override_get_db():
        raise RuntimeError(
            f"connection failed postgresql://taskflow:{secret}@database:5432/db"
        )

    main.app.dependency_overrides[get_db] = override_get_db
    client = TestClient(main.app, raise_server_exceptions=False)
    try:
        response = client.get(
            "/health",
            headers={REQUEST_ID_HEADER: "unexpected-error-1"},
        )
    finally:
        client.close()
        main.app.dependency_overrides.pop(get_db, None)

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert response.headers[REQUEST_ID_HEADER] == "unexpected-error-1"
    assert secret not in response.text
    assert secret not in caplog.text
    assert "request.failed" in caplog.text
    assert "File " in caplog.text
    assert "postgresql://[REDACTED]@" in caplog.text


def test_exception_handler_is_a_safe_fallback_for_middleware_failures(
    caplog,
    monkeypatch,
):
    """If logging setup fails, the outer handler still returns a safe response."""

    def fail_set_request_id(value):
        raise RuntimeError(
            "middleware failed postgresql://user:topsecret@database/db"
        )

    monkeypatch.setattr(main, "set_request_id", fail_set_request_id)
    client = TestClient(main.app, raise_server_exceptions=False)
    try:
        response = client.get(
            "/health",
            headers={REQUEST_ID_HEADER: "middleware-error-1"},
        )
    finally:
        client.close()

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert response.headers[REQUEST_ID_HEADER] == "middleware-error-1"
    assert "topsecret" not in caplog.text
    assert "unhandled_exception" in caplog.text


def test_unexpected_exception_without_request_id_generates_one(caplog):
    def override_get_db():
        raise ValueError("unexpected failure")

    main.app.dependency_overrides[get_db] = override_get_db
    client = TestClient(main.app, raise_server_exceptions=False)
    try:
        response = client.get("/health")
    finally:
        client.close()
        main.app.dependency_overrides.pop(get_db, None)

    assert response.status_code == 500
    request_id = response.headers[REQUEST_ID_HEADER]
    assert re.fullmatch(r"[0-9a-f]{32}", request_id)
    assert f"request_id={request_id}" in caplog.text


def test_database_error_context_omits_sql_and_bound_parameters():
    original = SimpleNamespace(
        pgcode="23505",
        diag=SimpleNamespace(constraint_name="users_email_key"),
    )
    exc = IntegrityError(
        "INSERT INTO users (email) VALUES (?)",
        ("private@example.com", "secret-password-hash"),
        original,
    )

    context = database_error_context(exc)

    assert "error_type=IntegrityError" in context
    assert "pgcode=23505" in context
    assert "constraint=users_email_key" in context
    assert "private@example.com" not in context
    assert "secret-password-hash" not in context
    assert "INSERT INTO" not in context


def test_database_error_context_uses_original_driver_code():
    original = SimpleNamespace(sqlite_errorname="SQLITE_CONSTRAINT_UNIQUE")
    exc = OperationalError("SELECT 1", {}, original)

    context = database_error_context(exc)

    assert "sqlite_errorname=SQLITE_CONSTRAINT_UNIQUE" in context


def test_redact_secrets_handles_common_credential_shapes():
    text = (
        "jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.signature "
        "Authorization: Bearer abc.def.ghi "
        "postgresql://taskflow:super-secret@db:5432/taskflow "
        "password=hunter2 api_key=abc123"
    )

    redacted = redact_secrets(text)

    for secret in (
        "eyJhbGciOiJIUzI1NiJ9",
        "abc.def.ghi",
        "super-secret",
        "hunter2",
        "abc123",
    ):
        assert secret not in redacted
    assert "[REDACTED_JWT]" in redacted
    assert "postgresql://[REDACTED]@" in redacted
    assert "Bearer [REDACTED]" in redacted


def test_redact_secrets_leaves_empty_and_safe_text_unchanged():
    assert redact_secrets("") == ""
    assert redact_secrets("database unavailable") == "database unavailable"


def test_safe_exception_summary_is_bounded_and_redacted():
    summary = safe_exception_summary(
        RuntimeError("x" * 400 + " password=secret"),
        max_length=80,
    )

    assert len(summary) <= 80
    assert summary.endswith("...")
    assert "secret" not in summary


def test_resolve_request_id_accepts_only_safe_values():
    assert resolve_request_id("abc-123") == "abc-123"
    assert resolve_request_id(None) != resolve_request_id(None)
    assert re.fullmatch(r"[0-9a-f]{32}", resolve_request_id("contains space"))
    assert re.fullmatch(r"[0-9a-f]{32}", resolve_request_id("x" * 200))


def test_sanitize_log_value_escapes_control_characters_and_bounds_length():
    assert sanitize_log_value("a\nb\tc") == "a\\x0ab\\x09c"
    assert sanitize_log_value("x" * 20, max_length=10) == "xxxxxxx..."
    assert len(sanitize_log_value("x" * 20, max_length=10)) == 10


def test_request_log_fields_redacts_credential_shaped_paths():
    request = SimpleNamespace(
        method="GET",
        url=SimpleNamespace(
            path="/tasks/eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.signature\nforged"
        ),
    )

    fields = request_log_fields(
        request,
        status_code=200,
        duration_ms=1.0,
        request_id="req-2",
    )

    assert "[REDACTED_JWT]" in fields["path"]
    assert "\\x0a" in fields["path"]
    assert "forged" in fields["path"]


def test_request_log_fields_exclude_headers_and_query_strings():
    request = SimpleNamespace(
        method="GET",
        url=SimpleNamespace(path="/tasks"),
        headers={"Authorization": "Bearer secret"},
    )

    fields = request_log_fields(
        request,
        status_code=200,
        duration_ms=12.345,
        request_id="req-1",
    )

    assert fields == {
        "method": "GET",
        "path": "/tasks",
        "status_code": 200,
        "duration_ms": 12.35,
        "request_id": "req-1",
    }


def test_configure_logging_uses_environment_level_and_is_idempotent(monkeypatch):
    logger = get_logger()
    original_level = logger.level
    original_handlers = list(logger.handlers)

    try:
        monkeypatch.setenv(LOG_LEVEL_ENV_VAR, "debug")
        configured = configure_logging()

        assert configured is logger
        assert logger.level == logging.DEBUG
        assert logging.getLogger().handlers or logger.handlers

        monkeypatch.setenv(LOG_LEVEL_ENV_VAR, "not-a-real-level")
        configure_logging()

        assert logger.level == logging.INFO
    finally:
        logger.setLevel(original_level)
        for handler in list(logger.handlers):
            if handler not in original_handlers:
                logger.removeHandler(handler)


def test_configure_logging_adds_a_handler_when_root_has_none(monkeypatch):
    """Uvicorn configures its own loggers, so the app must emit its own records."""
    root_logger = logging.getLogger()
    app_logger = get_logger()
    original_root_handlers = list(root_logger.handlers)
    original_app_handlers = list(app_logger.handlers)
    original_level = app_logger.level

    try:
        root_logger.handlers.clear()
        app_logger.handlers.clear()
        monkeypatch.setenv(LOG_LEVEL_ENV_VAR, "INFO")

        configure_logging()

        assert len(app_logger.handlers) == 1
        assert isinstance(app_logger.handlers[0], logging.StreamHandler)
        assert app_logger.level == logging.INFO
    finally:
        app_logger.setLevel(original_level)
        app_logger.handlers.clear()
        app_logger.handlers.extend(original_app_handlers)
        root_logger.handlers.clear()
        root_logger.handlers.extend(original_root_handlers)
