"""Migration tests for the pgvector ingestion schema.

SQLite always runs, proving the local fallback still upgrades and downgrades.
The PostgreSQL branch only runs when ``TASKFLOW_TEST_POSTGRES_URL`` points at a
disposable PostgreSQL database with pgvector available.
"""

import os
from contextlib import redirect_stdout
from io import StringIO

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import make_url
from sqlalchemy.schema import CreateTable

from database import normalize_database_url
from models import DocumentChunk, LlmCall

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
ALEMBIC_INI = os.path.join(PROJECT_DIR, "alembic.ini")
HEAD_REVISION = "0008_add_usage_counters"
PRE_LLM_REVISION = "0006_add_conversation_memory"
PREVIOUS_REVISION = "0003_add_comments_table"
NEW_TABLES = {"documents", "document_chunks"}
CONVERSATION_TABLES = {"conversations", "messages"}


def alembic_config(database_url: str) -> Config:
    config = Config(ALEMBIC_INI)
    config.set_main_option("script_location", os.path.join(PROJECT_DIR, "alembic"))
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return config


def prepare_legacy_llm_calls_database(monkeypatch, tmp_path, filename):
    """Create a 0006 database with an out-of-band equivalent llm_calls table."""
    database_url = f"sqlite:///{(tmp_path / filename).as_posix()}"
    monkeypatch.setenv("TASKFLOW_DATABASE_URL", database_url)
    config = alembic_config(database_url)
    command.upgrade(config, PRE_LLM_REVISION)

    engine = create_engine(database_url)
    try:
        LlmCall.__table__.create(bind=engine)
    finally:
        engine.dispose()
    return database_url, config


def seed_llm_call_row(engine, email="legacy-owner@example.com"):
    """Insert an owner and one LLM call without using the current User ORM."""
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO users (email, hashed_password) "
                "VALUES (:email, :hashed_password)"
            ),
            {
                "email": email,
                "hashed_password": "test-only-hash",
            },
        )
        user_id = connection.execute(
            text("SELECT id FROM users WHERE email = :email"),
            {"email": email},
        ).scalar_one()
        connection.execute(
            text(
                "INSERT INTO llm_calls ("
                "user_id, model_name, prompt_tokens, completion_tokens, "
                "total_tokens, latency_ms, estimated_cost, currency"
                ") VALUES ("
                ":user_id, :model_name, :prompt_tokens, :completion_tokens, "
                ":total_tokens, :latency_ms, :estimated_cost, :currency"
                ")"
            ),
            {
                "user_id": user_id,
                "model_name": "legacy-model",
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
                "latency_ms": 42,
                "estimated_cost": "0.0001000000",
                "currency": "USD",
            },
        )
        call_id = connection.execute(
            text(
                "SELECT id FROM llm_calls WHERE model_name = 'legacy-model'"
            )
        ).scalar_one()
    return user_id, call_id


def current_revision(engine):
    with engine.connect() as connection:
        return connection.execute(
            text("SELECT version_num FROM alembic_version")
        ).scalar_one()


def upgrade_and_downgrade_sqlite(monkeypatch, tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'migrations.db').as_posix()}"
    monkeypatch.setenv("TASKFLOW_DATABASE_URL", database_url)
    config = alembic_config(database_url)

    command.upgrade(config, "head")

    engine = create_engine(database_url)
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        assert NEW_TABLES <= tables
        assert "embedding" in {
            column["name"] for column in inspector.get_columns("document_chunks")
        }
        document_columns = {
            column["name"]: column
            for column in inspector.get_columns("documents")
        }
        assert {
            "user_id",
            "ingest_status",
            "ingest_error",
            "ingest_job_id",
        } <= set(document_columns)
        assert document_columns["ingest_status"]["nullable"] is False
        document_indexes = {
            index["name"]: index
            for index in inspector.get_indexes("documents")
        }
        assert document_indexes["ix_documents_ingest_job_id"]["unique"] == 1
        constraints = inspector.get_unique_constraints("document_chunks")
        assert any(
            constraint["name"] == "uq_document_chunks_document_chunk"
            for constraint in constraints
        )
        assert CONVERSATION_TABLES <= tables
        assert {
            "id",
            "user_id",
            "created_at",
            "updated_at",
        } <= {
            column["name"] for column in inspector.get_columns("conversations")
        }
        message_columns = {
            column["name"]: column
            for column in inspector.get_columns("messages")
        }
        assert {"id", "conversation_id", "role", "content", "created_at"} <= set(
            message_columns
        )
        assert message_columns["role"]["nullable"] is False
        assert {
            index["name"] for index in inspector.get_indexes("messages")
        } >= {"ix_messages_conversation_id"}
        assert {
            index["name"] for index in inspector.get_indexes("conversations")
        } >= {"ix_conversations_user_id"}
        assert "llm_calls" in tables
        user_columns = {
            column["name"]: column
            for column in inspector.get_columns("users")
        }
        assert "is_admin" in user_columns
        assert user_columns["is_admin"]["nullable"] is False
        llm_call_columns = {
            column["name"]: column
            for column in inspector.get_columns("llm_calls")
        }
        assert {
            "id",
            "user_id",
            "model_name",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "latency_ms",
            "estimated_cost",
            "currency",
            "created_at",
        } <= set(llm_call_columns)
        assert llm_call_columns["latency_ms"]["nullable"] is False
        assert llm_call_columns["estimated_cost"]["nullable"] is True
        assert {
            index["name"] for index in inspector.get_indexes("llm_calls")
        } >= {"ix_llm_calls_user_id", "ix_llm_calls_created_at"}
        assert "usage_counters" in tables
        usage_columns = {
            column["name"]: column
            for column in inspector.get_columns("usage_counters")
        }
        assert {
            "id",
            "user_id",
            "usage_date",
            "request_count",
        } <= set(usage_columns)
        assert usage_columns["request_count"]["nullable"] is False
        assert {
            constraint["name"]
            for constraint in inspector.get_unique_constraints("usage_counters")
        } >= {"uq_usage_counters_user_date"}
        assert {
            index["name"] for index in inspector.get_indexes("usage_counters")
        } >= {"ix_usage_counters_user_id"}
        assert current_revision(engine) == HEAD_REVISION
    finally:
        engine.dispose()

    command.downgrade(config, PREVIOUS_REVISION)

    engine = create_engine(database_url)
    try:
        remaining = set(inspect(engine).get_table_names())
        assert not ((NEW_TABLES | CONVERSATION_TABLES) & remaining)
        assert "llm_calls" not in remaining
        assert "usage_counters" not in remaining
        assert "is_admin" not in {
            column["name"] for column in inspect(engine).get_columns("users")
        }
        assert "tasks" in remaining
    finally:
        engine.dispose()


def test_sqlite_migration_upgrade_and_downgrade(monkeypatch, tmp_path):
    upgrade_and_downgrade_sqlite(monkeypatch, tmp_path)


def test_sqlite_reconciliation_preserves_existing_llm_calls_and_adds_admin_flag(
    monkeypatch, tmp_path
):
    database_url, config = prepare_legacy_llm_calls_database(
        monkeypatch, tmp_path, "legacy-llm-calls.db"
    )
    engine = create_engine(database_url)
    try:
        user_id, call_id = seed_llm_call_row(engine)
        assert "is_admin" not in {
            column["name"] for column in inspect(engine).get_columns("users")
        }
    finally:
        engine.dispose()

    command.upgrade(config, "head")

    engine = create_engine(database_url)
    try:
        inspector = inspect(engine)
        assert current_revision(engine) == HEAD_REVISION
        user_columns = {
            column["name"]: column
            for column in inspector.get_columns("users")
        }
        assert "is_admin" in user_columns
        assert user_columns["is_admin"]["nullable"] is False
        assert str(user_columns["is_admin"]["default"]).lower() in {
            "false",
            "0",
        }
        with engine.connect() as connection:
            preserved = connection.execute(
                text(
                    "SELECT id, user_id, model_name, prompt_tokens, "
                    "completion_tokens, total_tokens, latency_ms, currency "
                    "FROM llm_calls"
                )
            ).one()
            admin_value = connection.execute(
                text("SELECT is_admin FROM users WHERE id = :user_id"),
                {"user_id": user_id},
            ).scalar_one()
        assert tuple(preserved) == (
            call_id,
            user_id,
            "legacy-model",
            11,
            7,
            18,
            42,
            "USD",
        )
        assert not bool(admin_value)
        assert "usage_counters" in set(inspector.get_table_names())
    finally:
        engine.dispose()


def test_sqlite_reconciliation_accepts_existing_valid_admin_flag(
    monkeypatch, tmp_path
):
    database_url, config = prepare_legacy_llm_calls_database(
        monkeypatch, tmp_path, "existing-admin.db"
    )
    engine = create_engine(database_url)
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "ALTER TABLE users ADD COLUMN is_admin "
                "BOOLEAN NOT NULL DEFAULT false"
            )
            connection.execute(
                text(
                    "INSERT INTO users (email, hashed_password, is_admin) "
                    "VALUES (:email, :hashed_password, :is_admin)"
                ),
                {
                    "email": "existing-admin@example.com",
                    "hashed_password": "test-only-hash",
                    "is_admin": True,
                },
            )
    finally:
        engine.dispose()

    command.upgrade(config, "head")

    engine = create_engine(database_url)
    try:
        inspector = inspect(engine)
        assert current_revision(engine) == HEAD_REVISION
        assert "llm_calls" in set(inspector.get_table_names())
        assert "usage_counters" in set(inspector.get_table_names())
        with engine.connect() as connection:
            is_admin = connection.execute(
                text(
                    "SELECT is_admin FROM users "
                    "WHERE email = 'existing-admin@example.com'"
                )
            ).scalar_one()
        assert bool(is_admin) is True
        user_columns = {
            column["name"]: column
            for column in inspector.get_columns("users")
        }
        assert user_columns["is_admin"]["nullable"] is False
    finally:
        engine.dispose()


def test_sqlite_drift_failure_preserves_llm_data_and_revision(
    monkeypatch, tmp_path
):
    database_url, config = prepare_legacy_llm_calls_database(
        monkeypatch, tmp_path, "drifted-llm-calls.db"
    )
    engine = create_engine(database_url)
    try:
        user_id, call_id = seed_llm_call_row(engine)
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "DROP INDEX ix_llm_calls_created_at"
            )
    finally:
        engine.dispose()

    with pytest.raises(RuntimeError, match="Schema drift detected") as error:
        command.upgrade(config, "head")
    assert "ix_llm_calls_created_at" in str(error.value)

    engine = create_engine(database_url)
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        assert current_revision(engine) == PRE_LLM_REVISION
        assert "llm_calls" in tables
        assert "usage_counters" not in tables
        assert "is_admin" not in {
            column["name"] for column in inspector.get_columns("users")
        }
        assert "ix_llm_calls_created_at" not in {
            index["name"] for index in inspector.get_indexes("llm_calls")
        }
        with engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT id, user_id, model_name, latency_ms "
                    "FROM llm_calls"
                )
            ).all()
        assert [tuple(row) for row in rows] == [
            (call_id, user_id, "legacy-model", 42)
        ]
    finally:
        engine.dispose()


def test_sqlite_reconciliation_rejects_drifted_admin_flag(
    monkeypatch, tmp_path
):
    database_url, config = prepare_legacy_llm_calls_database(
        monkeypatch, tmp_path, "drifted-admin.db"
    )
    engine = create_engine(database_url)
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(
                "ALTER TABLE users ADD COLUMN is_admin BOOLEAN NULL"
            )
    finally:
        engine.dispose()

    with pytest.raises(RuntimeError, match="users.is_admin"):
        command.upgrade(config, "head")

    engine = create_engine(database_url)
    try:
        assert current_revision(engine) == PRE_LLM_REVISION
        assert "usage_counters" not in set(
            inspect(engine).get_table_names()
        )
    finally:
        engine.dispose()


def test_vector_column_compiles_for_postgres_and_sqlite():
    postgres_sql = str(
        CreateTable(DocumentChunk.__table__).compile(dialect=postgresql.dialect())
    )
    sqlite_sql = str(
        CreateTable(DocumentChunk.__table__).compile(dialect=sqlite.dialect())
    )

    assert "embedding vector(3072) NOT NULL" in postgres_sql
    assert "embedding JSON NOT NULL" in sqlite_sql


def test_postgresql_offline_migration_sql_enables_pgvector_and_hnsw(monkeypatch):
    database_url = "postgresql+psycopg://user:test-only@localhost/taskflow"
    monkeypatch.setenv("TASKFLOW_DATABASE_URL", database_url)
    config = alembic_config(database_url)
    output = StringIO()

    with redirect_stdout(output):
        command.upgrade(config, "head", sql=True)

    sql = output.getvalue()
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "vector(3072)" in sql
    assert "USING hnsw" in sql
    assert "halfvec(3072)" in sql
    assert "halfvec_cosine_ops" in sql
    assert "CREATE TABLE conversations" in sql
    assert "CREATE TABLE messages" in sql
    assert "ADD COLUMN is_admin" in sql
    assert "CREATE TABLE llm_calls" in sql
    assert "CREATE INDEX ix_llm_calls_user_id" in sql
    assert "CREATE INDEX ix_llm_calls_created_at" in sql
    assert "CREATE TABLE usage_counters" in sql
    assert "CREATE INDEX ix_usage_counters_user_id" in sql


def test_postgresql_migration_upgrade_and_downgrade(monkeypatch):
    configured = os.getenv("TASKFLOW_TEST_POSTGRES_URL", "").strip()
    if not configured:
        pytest.skip("TASKFLOW_TEST_POSTGRES_URL is not set")

    database_url = normalize_database_url(configured)
    url = make_url(database_url)
    if url.get_backend_name() != "postgresql":
        pytest.skip("TASKFLOW_TEST_POSTGRES_URL is not PostgreSQL")

    engine = create_engine(database_url, pool_pre_ping=True)
    try:
        with engine.connect() as connection:
            available = connection.execute(
                text(
                    "SELECT 1 FROM pg_available_extensions "
                    "WHERE name = 'vector'"
                )
            ).first()
        if available is None:
            pytest.skip("pgvector is not available on this PostgreSQL server")

        monkeypatch.setenv("TASKFLOW_DATABASE_URL", database_url)
        config = alembic_config(database_url)
        command.upgrade(config, "head")

        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        assert NEW_TABLES <= tables
        assert {
            "user_id",
            "ingest_status",
            "ingest_error",
            "ingest_job_id",
        } <= {column["name"] for column in inspector.get_columns("documents")}

        with engine.connect() as connection:
            extension = connection.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ).first()
            embedding_type = connection.execute(
                text(
                    """
                    SELECT format_type(a.atttypid, a.atttypmod)
                    FROM pg_attribute a
                    JOIN pg_class c ON c.oid = a.attrelid
                    WHERE c.relname = 'document_chunks'
                      AND a.attname = 'embedding'
                    """
                )
            ).scalar_one()
            index_definition = connection.execute(
                text(
                    "SELECT indexdef FROM pg_indexes "
                    "WHERE indexname = 'ix_document_chunks_embedding_hnsw'"
                )
            ).scalar_one_or_none()

        assert extension is not None
        assert embedding_type == "vector(3072)"
        assert index_definition is not None
        assert "hnsw" in index_definition.lower()
        assert "halfvec" in index_definition.lower()

        constraints = inspector.get_unique_constraints("document_chunks")
        assert any(
            constraint["name"] == "uq_document_chunks_document_chunk"
            for constraint in constraints
        )
        assert CONVERSATION_TABLES <= tables

        command.downgrade(config, PREVIOUS_REVISION)
        remaining = set(inspect(engine).get_table_names())
        assert not ((NEW_TABLES | CONVERSATION_TABLES) & remaining)
    finally:
        engine.dispose()
