"""Tests for database engine, session, and startup helpers."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

import database
from models import Task


def test_create_database_engine_sqlite_connects_and_selects(tmp_path):
    """SQLite engines keep the thread-sharing option and are usable."""
    database_path = tmp_path / "engine-test.db"
    engine = database.create_database_engine(
        f"sqlite:///{database_path.as_posix()}"
    )

    try:
        assert engine.dialect.name == "sqlite"
        with engine.connect() as connection:
            assert connection.exec_driver_sql("SELECT 1").scalar() == 1
    finally:
        engine.dispose()


def test_create_database_engine_uses_pre_ping_for_non_sqlite(monkeypatch):
    """Non-SQLite engines enable pool_pre_ping so stale sockets are replaced."""
    calls = {}
    sentinel = object()

    def fake_create_engine(database_url, **kwargs):
        calls["url"] = database_url
        calls["kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr(database, "create_engine", fake_create_engine)

    result = database.create_database_engine(
        "postgresql+psycopg://user:test-only@db:5432/taskflow"
    )

    assert result is sentinel
    assert calls["url"].startswith("postgresql+psycopg://")
    assert calls["kwargs"] == {"pool_pre_ping": True}


def test_normalize_database_url_selects_psycopg_for_render_urls():
    """Render's generic PostgreSQL scheme must use the installed psycopg 3."""
    expected = "postgresql+psycopg://user:test-only@db:5432/taskflow"

    assert (
        database.normalize_database_url(
            "postgresql://user:test-only@db:5432/taskflow"
        )
        == expected
    )
    assert (
        database.normalize_database_url(
            "postgres://user:test-only@db:5432/taskflow"
        )
        == expected
    )


def test_normalize_database_url_leaves_explicit_and_sqlite_urls_unchanged():
    """Do not rewrite a driver the operator chose or a local SQLite URL."""
    explicit = "postgresql+psycopg://user:test-only@db:5432/taskflow"
    sqlite = "sqlite:///./taskflow.db"

    assert database.normalize_database_url(explicit) == explicit
    assert database.normalize_database_url(sqlite) == sqlite


def test_resolve_database_url_defaults_to_local_sqlite():
    """An unset DATABASE_URL keeps the existing local SQLite file."""
    url, source = database.resolve_database_url(None, in_container=False)

    assert url == database.DEFAULT_DATABASE_URL
    assert source == "local-default"


def test_resolve_database_url_ignores_compose_host_outside_container():
    """A Windows/local process must not try to resolve the Compose ``db`` host."""
    url, source = database.resolve_database_url(
        "postgresql+psycopg://taskflow:test-only@db:5432/taskflow",
        in_container=False,
    )

    assert url == database.DEFAULT_DATABASE_URL
    assert source == "local-default-compose-host"


def test_resolve_database_url_uses_compose_host_inside_container():
    """Inside Compose the service hostname is resolvable and must be used."""
    configured = "postgresql+psycopg://taskflow:test-only@db:5432/taskflow"

    url, source = database.resolve_database_url(configured, in_container=True)

    assert url == configured
    assert source == "environment"


def test_resolve_database_url_preserves_deployment_postgres():
    """Render and other deployments keep their real PostgreSQL URL."""
    configured = "postgresql://user:test-only@dpg-example.oregon-postgres.render.com/taskflow"

    url, source = database.resolve_database_url(configured, in_container=False)

    assert url == "postgresql+psycopg://user:test-only@dpg-example.oregon-postgres.render.com/taskflow"
    assert source == "environment"


def test_resolve_database_url_preserves_explicit_local_sqlite():
    """A user-selected local SQLite path is never replaced."""
    configured = "sqlite:///./custom-local.db"

    url, source = database.resolve_database_url(configured, in_container=False)

    assert url == configured
    assert source == "environment"


def test_running_in_container_honors_runtime_marker(monkeypatch):
    """Compose can pin container mode explicitly instead of relying on files."""
    monkeypatch.setenv(database.RUNTIME_ENV_VAR, "docker")

    assert database.running_in_container() is True


def test_running_in_container_honors_kubernetes_marker(monkeypatch):
    """Kubernetes deployments are containers even without Docker files."""
    monkeypatch.delenv(database.RUNTIME_ENV_VAR, raising=False)
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")

    assert database.running_in_container() is True


def test_database_hostname_returns_none_for_malformed_url():
    """A malformed URL cannot accidentally match the Compose hostname."""
    assert database.database_hostname("postgresql://[") is None
    assert database.is_compose_service_url("postgresql://[") is False


def test_database_backend_label_has_no_credentials():
    """The startup diagnostic exposes only the dialect name."""
    assert database.DATABASE_BACKEND in {"sqlite", "postgresql"}
    assert "@" not in database.DATABASE_BACKEND


def test_sqlite_listener_enables_foreign_keys(monkeypatch):
    """The connect listener must execute the SQLite foreign-key pragma."""
    executed = []
    cursor = MagicMock()
    cursor.execute.side_effect = executed.append
    connection = MagicMock()
    connection.cursor.return_value = cursor

    monkeypatch.setattr(
        database,
        "engine",
        SimpleNamespace(dialect=SimpleNamespace(name="sqlite")),
    )

    database._enable_sqlite_foreign_keys(connection, None)

    assert executed == ["PRAGMA foreign_keys=ON"]
    cursor.close.assert_called_once_with()


def test_sqlite_listener_is_a_noop_for_postgresql(monkeypatch):
    """PostgreSQL enforces foreign keys itself, so no pragma is issued."""
    connection = MagicMock()

    monkeypatch.setattr(
        database,
        "engine",
        SimpleNamespace(dialect=SimpleNamespace(name="postgresql")),
    )

    database._enable_sqlite_foreign_keys(connection, None)

    connection.cursor.assert_not_called()


def test_get_db_yields_a_session_and_closes_it(monkeypatch):
    """A successful request session is always closed, not rolled back."""
    session = MagicMock()
    monkeypatch.setattr(database, "SessionLocal", lambda: session)

    generator = database.get_db()
    assert next(generator) is session

    generator.close()

    session.close.assert_called_once_with()
    session.rollback.assert_not_called()


def test_get_db_rolls_back_and_reraises_on_error(monkeypatch):
    """A failing request must roll back, propagate, and still close."""
    session = MagicMock()
    monkeypatch.setattr(database, "SessionLocal", lambda: session)

    generator = database.get_db()
    assert next(generator) is session

    with pytest.raises(RuntimeError, match="request failed"):
        generator.throw(RuntimeError("request failed"))

    session.rollback.assert_called_once_with()
    session.close.assert_called_once_with()


def test_init_db_creates_all_registered_tables_for_sqlite(monkeypatch):
    """SQLite local/test startup keeps creating missing tables."""
    engine = SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))
    create_all = MagicMock()
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database.Base.metadata, "create_all", create_all)

    database.init_db()

    create_all.assert_called_once_with(bind=engine)


def test_init_db_does_not_create_tables_for_postgresql(monkeypatch):
    """Alembic owns PostgreSQL schema; startup must not create tables."""
    engine = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
    create_all = MagicMock()
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database.Base.metadata, "create_all", create_all)

    database.init_db()

    create_all.assert_not_called()


def test_task_ddl_uses_a_postgresql_boolean_default():
    """SQLite accepted ``DEFAULT 0``, but PostgreSQL requires a boolean literal."""
    ddl = str(
        CreateTable(Task.__table__).compile(dialect=postgresql.dialect())
    )

    assert "completed BOOLEAN DEFAULT false NOT NULL" in ddl
    assert "completed BOOLEAN DEFAULT 0" not in ddl
