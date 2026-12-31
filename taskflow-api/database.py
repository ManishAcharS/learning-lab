"""Database configuration and request-scoped sessions for TaskFlow."""

import os
from collections.abc import Generator
from pathlib import Path
from urllib.parse import urlsplit

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

PROJECT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_DIR / "taskflow.db"
DEFAULT_DATABASE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"

# Docker Compose names its PostgreSQL service ``db``. That hostname only
# resolves inside the Compose network, so a Windows/local process must not use
# it even if ``--env-file .env`` injected the Compose URL before this module ran.
COMPOSE_DATABASE_HOST = "db"
RUNTIME_ENV_VAR = "TASKFLOW_RUNTIME"
CONTAINER_RUNTIME_VALUES = frozenset({"docker", "compose", "container"})


def running_in_container() -> bool:
    """Return True when Compose, Docker, or Kubernetes markers are present."""
    runtime = os.getenv(RUNTIME_ENV_VAR, "").strip().lower()
    if runtime in CONTAINER_RUNTIME_VALUES:
        return True
    if os.getenv("KUBERNETES_SERVICE_HOST"):
        return True
    return Path("/.dockerenv").exists()


def database_hostname(database_url: str) -> str | None:
    """Return the URL hostname without exposing credentials or the full URL."""
    try:
        return urlsplit(database_url).hostname
    except ValueError:
        return None


def is_compose_service_url(database_url: str) -> bool:
    """Whether the URL points at the Compose-only PostgreSQL service host."""
    hostname = database_hostname(database_url)
    return hostname is not None and hostname.lower() == COMPOSE_DATABASE_HOST


def resolve_database_url(
    configured_url: str | None,
    *,
    in_container: bool,
) -> tuple[str, str]:
    """Select the database URL and a safe source label.

    ``DATABASE_URL`` wins when it is a real local or deployment URL. A Compose
    URL containing the service hostname ``db`` is ignored outside a container,
    so Windows development falls back to SQLite instead of trying to resolve
    ``db``. Inside Compose the same URL is used unchanged.
    """
    configured = (configured_url or "").strip()
    if not configured:
        return DEFAULT_DATABASE_URL, "local-default"
    if is_compose_service_url(configured) and not in_container:
        return DEFAULT_DATABASE_URL, "local-default-compose-host"
    return normalize_database_url(configured), "environment"


def normalize_database_url(database_url: str) -> str:
    """Select the installed psycopg 3 driver for PostgreSQL URLs.

    Render's managed Postgres connection string uses the generic
    ``postgresql://`` (or legacy ``postgres://``) scheme. SQLAlchemy would
    otherwise look for psycopg2, but this project installs psycopg 3.
    Explicit driver URLs and SQLite URLs are left unchanged.
    """
    if database_url.startswith("postgres://"):
        return "postgresql+psycopg://" + database_url[len("postgres://"):]
    if database_url.startswith("postgresql://"):
        return "postgresql+psycopg://" + database_url[len("postgresql://"):]
    return database_url


# ``DATABASE_URL`` lets containers and other deployments point the application
# at PostgreSQL. Local development keeps using the existing SQLite file when
# the variable is unset or still contains the Compose-only ``db`` host.
DATABASE_URL, DATABASE_SOURCE = resolve_database_url(
    os.getenv("DATABASE_URL"),
    in_container=running_in_container(),
)
DATABASE_BACKEND = urlsplit(DATABASE_URL).scheme.split("+", 1)[0]


class Base(DeclarativeBase):
    """Base class shared by all SQLAlchemy ORM models."""


def create_database_engine(database_url: str) -> Engine:
    """Create an engine with the options required by the target dialect."""
    if database_url.startswith("sqlite"):
        # check_same_thread=False allows FastAPI's thread pool to share
        # connections while each request still gets its own session.
        return create_engine(
            database_url,
            connect_args={"check_same_thread": False},
        )

    # Recycle stale connections instead of handing a dead socket to a request,
    # which also lets the health check recover after PostgreSQL restarts.
    return create_engine(database_url, pool_pre_ping=True)


engine = create_database_engine(DATABASE_URL)


@event.listens_for(engine, "connect")
def _enable_sqlite_foreign_keys(dbapi_connection, connection_record) -> None:
    """Make SQLite enforce foreign keys, including ON DELETE CASCADE.

    SQLite disables foreign-key enforcement per connection by default, so
    without this pragma the database-level cascades declared by the models and
    migrations would not run. PostgreSQL always enforces them, so this listener
    only attaches when the configured URL uses SQLite.
    """
    if engine.dialect.name != "sqlite":
        return

    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)


def get_db() -> Generator[Session, None, None]:
    """Yield one request-scoped session and always clean it up afterward."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        # Roll back any pending work, then re-raise so the error is not hidden.
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    """Create missing tables only for local SQLite development/test databases.

    PostgreSQL schema is owned exclusively by Alembic, which runs before the
    application starts. ``create_all`` must never create production tables
    independently of migration history. SQLite retains its lightweight startup
    initialization behavior for local development and tests.
    """
    if engine.dialect.name != "sqlite":
        return

    # Import models so their tables are registered on Base.metadata.
    from models import (  # noqa: F401
        Comment,
        Conversation,
        Document,
        DocumentChunk,
        LlmCall,
        Message,
        Task,
        User,
    )

    Base.metadata.create_all(bind=engine)
