"""Tests for the TaskFlow FastAPI application."""

import json
import logging
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

import main
from ai_service import get_ai_service
from database import DATABASE_PATH, Base, get_db
from deps import JWT_SECRET_ENV_VAR
from models import Task, User
from observability import APP_LOGGER_NAME
from security import create_access_token, hash_password

# Test-only signing key. Production code reads TASKFLOW_JWT_SECRET.
TEST_SECRET = (
    "test-only-main-suite-secret-never-use-in-production-"
    "with-enough-length-for-hs256-tests"
)

SEED_TASKS = [
    {"id": 1, "title": "Learn FastAPI", "completed": False},
    {"id": 2, "title": "Build my first API", "completed": False},
    {"id": 3, "title": "i want to become rich", "completed": False},
]

# Fields the client controls through the API. Server-generated fields such as
# created_at are deliberately excluded so the seeded fixtures stay stable.
CLIENT_FIELDS = ("id", "title", "completed")


def without_server_fields(task):
    """Drop database-generated fields before comparing with SEED_TASKS."""
    return {field: task[field] for field in CLIENT_FIELDS}


def validation_error_fields(response):
    """Return the standardized validation field list after checking its shape."""
    payload = response.json()
    assert payload["error"] == "validation_error"
    return payload["fields"]


@pytest.fixture(autouse=True)
def configure_jwt_secret(monkeypatch):
    """Provide a test signing key for task-route authentication."""
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, TEST_SECRET)


@pytest.fixture(autouse=True)
def reset_ai_service_cache():
    """Keep the process-wide AI configuration isolated between tests."""
    get_ai_service.cache_clear()
    yield
    get_ai_service.cache_clear()


def test_load_local_environment_uses_project_dotenv(monkeypatch):
    """A bare uvicorn start should read the project .env without overriding env."""
    calls = []
    monkeypatch.setattr(
        main,
        "load_dotenv",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    main.load_local_environment()

    assert calls == [((main.DOTENV_PATH,), {"override": False})]


def test_load_local_environment_reads_file_without_overriding(
    monkeypatch,
    tmp_path,
):
    """File values load for local runs, but process values always win."""
    variable = "TASKFLOW_DOTENV_TEST"
    dotenv_file = tmp_path / ".env"
    monkeypatch.setattr(main, "DOTENV_PATH", dotenv_file)
    monkeypatch.delenv(variable, raising=False)
    dotenv_file.write_text(f"{variable}=from-file\n", encoding="utf-8")

    main.load_local_environment()
    assert os.environ[variable] == "from-file"

    monkeypatch.setenv(variable, "from-process")
    dotenv_file.write_text(f"{variable}=changed-in-file\n", encoding="utf-8")
    main.load_local_environment()
    assert os.environ[variable] == "from-process"


def test_load_local_environment_handles_unreadable_dotenv(monkeypatch):
    """A process model remains the source when .env cannot be inspected."""
    monkeypatch.setenv("GEMINI_MODEL", "process-model")
    monkeypatch.setattr(
        main,
        "dotenv_values",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("unreadable")),
    )
    monkeypatch.setattr(main, "load_dotenv", lambda *args, **kwargs: None)

    main.load_local_environment()

    assert main.AI_MODEL_SOURCE == "process"


def test_lifespan_loads_environment_before_startup(monkeypatch):
    """The startup hook must load .env before logging, AI, and database setup."""
    calls = []
    monkeypatch.setattr(
        main,
        "load_local_environment",
        lambda: calls.append("environment"),
    )
    monkeypatch.setattr(
        main,
        "configure_logging",
        lambda: calls.append("logging"),
    )
    monkeypatch.setattr(
        main,
        "log_ai_configuration",
        lambda: calls.append("ai"),
    )
    monkeypatch.setattr(
        main,
        "log_database_configuration",
        lambda: calls.append("database-config"),
    )
    monkeypatch.setattr(main, "init_db", lambda: calls.append("database"))

    with TestClient(main.app):
        pass

    assert calls == [
        "environment",
        "logging",
        "ai",
        "database-config",
        "database",
    ]


def test_uvicorn_startup_initializes_ai_from_dotenv(
    monkeypatch,
    tmp_path,
    caplog,
):
    """Simulate Uvicorn startup and confirm .env configures the cached service."""
    caplog.set_level(logging.INFO, logger=APP_LOGGER_NAME)
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "GEMINI_API_KEY=startup-test-key\n"
        "GEMINI_MODEL=startup-test-model\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(main, "DOTENV_PATH", dotenv_file)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(main, "configure_logging", lambda: None)
    monkeypatch.setattr(main, "init_db", lambda: None)

    with TestClient(main.app):
        service = get_ai_service()
        assert service.is_configured is True
        assert service.model == "startup-test-model"

    assert main.AI_MODEL_SOURCE == "dotenv"
    assert (
        "ai.configuration key_configured=True "
        "model=startup-test-model model_source=dotenv"
        in caplog.text
    )
    assert "startup-test-key" not in caplog.text


def test_database_configuration_log_has_no_credentials(monkeypatch, caplog):
    """The database diagnostic logs only a backend and safe source label."""
    caplog.set_level(logging.INFO, logger=APP_LOGGER_NAME)
    monkeypatch.setattr(main, "DATABASE_BACKEND", "postgresql")
    monkeypatch.setattr(main, "DATABASE_SOURCE", "environment")

    main.log_database_configuration()

    assert (
        "database.configuration backend=postgresql source=environment"
        in caplog.text
    )
    assert "postgresql+psycopg://" not in caplog.text


def test_uvicorn_startup_prefers_process_environment(
    monkeypatch,
    tmp_path,
):
    """Process environment values must win over the local .env file."""
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "GEMINI_API_KEY=file-key\n"
        "GEMINI_MODEL=file-model\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(main, "DOTENV_PATH", dotenv_file)
    monkeypatch.setenv("GEMINI_API_KEY", "process-key")
    monkeypatch.setenv("GEMINI_MODEL", "process-model")
    monkeypatch.setattr(main, "configure_logging", lambda: None)
    monkeypatch.setattr(main, "init_db", lambda: None)

    with TestClient(main.app):
        service = get_ai_service()
        assert service.is_configured is True
        assert service.model == "process-model"

    assert main.AI_MODEL_SOURCE == "process"


def test_fresh_process_startup_reports_process_model_override(tmp_path):
    """A real import/startup must explain a process GEMINI_MODEL override.

    This reproduces the live failure in a fresh interpreter: the shell exports
    the retired ``gemini-2.5-flash``, while ``.env`` contains the newer model.
    Process environment precedence is intentional, so the startup diagnostic
    must name the value actually used by the service and its ``process`` source.
    """
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "GEMINI_API_KEY=test-only-key\n"
        "GEMINI_MODEL=gemini-3.5-flash-lite\n",
        encoding="utf-8",
    )
    database_file = tmp_path / "startup.db"
    script = """
import io
import json
import logging
import os
from pathlib import Path

from fastapi.testclient import TestClient

import main
from ai_service import get_ai_service
from observability import APP_LOGGER_NAME

main.DOTENV_PATH = Path(os.environ["TASKFLOW_TEST_DOTENV"])
stream = io.StringIO()
handler = logging.StreamHandler(stream)
handler.setLevel(logging.INFO)
logging.getLogger(APP_LOGGER_NAME).addHandler(handler)

with TestClient(main.app):
    service = get_ai_service()
    print(json.dumps({
        "model": service.model,
        "source": main.AI_MODEL_SOURCE,
        "same_dependency": service is get_ai_service(),
    }))

print(stream.getvalue())
"""
    environment = os.environ.copy()
    environment.update(
        {
            "GEMINI_API_KEY": "test-only-key",
            "GEMINI_MODEL": "gemini-2.5-flash",
            "TASKFLOW_JWT_SECRET": TEST_SECRET,
            "TASKFLOW_TEST_DOTENV": str(dotenv_file),
            "DATABASE_URL": f"sqlite:///{database_file.as_posix()}",
        }
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parent,
        env=environment,
        capture_output=True,
        text=True,
        timeout=90,
    )

    assert completed.returncode == 0, completed.stderr
    result_line = next(
        line for line in completed.stdout.splitlines() if line.startswith("{")
    )
    result = json.loads(result_line)
    assert result == {
        "model": "gemini-2.5-flash",
        "source": "process",
        "same_dependency": True,
    }
    assert (
        "ai.configuration key_configured=True "
        "model=gemini-2.5-flash model_source=process"
        in completed.stdout
    )
    assert "test-only-key" not in completed.stdout


@pytest.fixture
def session_factory(tmp_path):
    """Create an isolated temporary SQLite database with the real schema.

    The production ``taskflow.db`` is never opened. Each test gets a fresh
    database file under pytest's ``tmp_path``, which is discarded afterward.
    """
    test_database = tmp_path / "test_taskflow.db"
    test_engine = create_engine(
        f"sqlite:///{test_database.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        expire_on_commit=False,
    )
    Base.metadata.create_all(bind=test_engine)

    try:
        yield TestingSessionLocal
    finally:
        test_engine.dispose()


@pytest.fixture
def user_id(session_factory):
    """Create the authenticated owner used by task API tests."""
    with session_factory() as session:
        user = User(
            email="tasks-owner@example.com",
            hashed_password=hash_password("SuperSecretPassword123!"),
        )
        session.add(user)
        session.commit()
        session.refresh(user)
        return user.id


@contextmanager
def api_client(session_factory, user_id):
    """Yield an authenticated TestClient using the fixture's temporary database."""
    with session_factory() as session:
        session.add_all(
            Task(
                id=task["id"],
                title=task["title"],
                completed=task["completed"],
                user_id=user_id,
            )
            for task in SEED_TASKS
        )
        session.commit()

    def override_get_db():
        session = session_factory()
        try:
            yield session
        except Exception:
            # Mirror production get_db: roll back, then let the error propagate.
            session.rollback()
            raise
        finally:
            session.close()

    token = create_access_token(str(user_id), TEST_SECRET)
    main.app.dependency_overrides[get_db] = override_get_db
    # Entering the TestClient as a context manager would run the app lifespan,
    # which initializes the real development database. These tests create their
    # own schema, so they use the client without triggering that startup hook.
    test_client = TestClient(
        main.app,
        headers={"Authorization": f"Bearer {token}"},
    )
    try:
        yield test_client
    finally:
        test_client.close()
        main.app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def client(session_factory, user_id):
    """Run each API test against its own temporary SQLite database."""
    with api_client(session_factory, user_id) as test_client:
        yield test_client


def test_health_returns_200(client):
    """The health endpoint should report the isolated database is reachable."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "message": "TaskFlow api is running",
        "database": "connected",
    }


def test_get_tasks_returns_expected_tasks(client):
    """The task list should contain exactly the seeded tasks."""
    response = client.get("/tasks")

    assert response.status_code == 200
    assert [
        without_server_fields(task) for task in response.json()
    ] == SEED_TASKS


def test_get_tasks_without_filter_returns_all_tasks(client):
    """Omitting the filter should preserve the original list behavior."""
    response = client.get("/tasks")

    assert response.status_code == 200
    assert [
        without_server_fields(task) for task in response.json()
    ] == SEED_TASKS


def test_get_tasks_filters_by_completed_true(client):
    """completed=true should return only completed tasks."""
    created = client.post(
        "/tasks",
        json={"title": "Write tests", "completed": True},
    ).json()

    response = client.get("/tasks", params={"completed": "true"})

    assert response.status_code == 200
    assert response.json() == [created]


def test_get_tasks_filters_by_completed_false(client):
    """completed=false should return only incomplete tasks."""
    response = client.get("/tasks", params={"completed": "false"})

    assert response.status_code == 200
    assert [
        without_server_fields(task) for task in response.json()
    ] == SEED_TASKS


def test_get_tasks_filter_returns_empty_list_when_no_task_matches(client):
    """A filter that matches nothing should return [], not 404."""
    response = client.get("/tasks", params={"completed": "true"})

    assert response.status_code == 200
    assert response.json() == []


@pytest.mark.parametrize(
    "value",
    ["not-a-boolean", "", "2"],
    ids=["text", "empty", "integer"],
)
def test_get_tasks_rejects_invalid_completed_filter(client, value):
    """A value that is not a boolean should fail query validation."""
    response = client.get("/tasks", params={"completed": value})

    assert response.status_code == 422
    assert any(
        error["field"] == "completed"
        for error in validation_error_fields(response)
    )


@pytest.mark.parametrize(
    ("sort_by", "sort_order", "expected_ids"),
    [
        ("id", "asc", [1, 2, 3, 4]),
        ("id", "desc", [4, 3, 2, 1]),
        ("title", "asc", [2, 1, 4, 3]),
        ("title", "desc", [3, 4, 1, 2]),
        ("completed", "asc", [1, 2, 3, 4]),
        ("completed", "desc", [4, 1, 2, 3]),
    ],
)
def test_get_tasks_supports_validated_sorting(
    client, sort_by, sort_order, expected_ids
):
    """Allowed sort fields and directions should order results in SQL."""
    # Add one completed task with a title that sorts after the seeded tasks.
    client.post("/tasks", json={"title": "Zebra task", "completed": True})

    response = client.get(
        "/tasks",
        params={"sort_by": sort_by, "sort_order": sort_order},
    )

    assert response.status_code == 200
    assert [task["id"] for task in response.json()] == expected_ids


@pytest.mark.parametrize(
    "params",
    [
        {"sort_by": "created_at"},
        {"sort_by": "priority"},
        {"sort_by": "due_date"},
        {"sort_by": "status"},
        {"sort_by": "id; DROP TABLE tasks"},
        {"sort_order": "sideways"},
    ],
    ids=[
        "unsupported-field",
        "invented-priority",
        "invented-due-date",
        "invented-status",
        "sql-injection",
        "invalid-direction",
    ],
)
def test_get_tasks_rejects_invalid_sort_parameters(client, params):
    """Only whitelisted sort fields and directions should be accepted."""
    response = client.get("/tasks", params=params)

    assert response.status_code == 422
    field = next(iter(params))
    assert any(
        error["field"] == field
        for error in validation_error_fields(response)
    )


def test_get_tasks_defaults_to_first_20_items(client, session_factory, user_id):
    """Omitting pagination parameters should use limit=20 and offset=0."""
    with session_factory() as session:
        session.add_all(
            Task(title=f"Extra task {index}", user_id=user_id)
            for index in range(22)
        )
        session.commit()

    response = client.get("/tasks")

    assert response.status_code == 200
    assert [task["id"] for task in response.json()] == list(range(1, 21))
    assert response.headers["X-Total-Count"] == "25"
    assert response.headers["X-Limit"] == "20"
    assert response.headers["X-Offset"] == "0"


def test_get_tasks_applies_custom_limit_and_offset(client):
    """A custom page should slice the SQL result, not the full Python list."""
    response = client.get("/tasks", params={"limit": 2, "offset": 1})

    assert response.status_code == 200
    assert [task["id"] for task in response.json()] == [2, 3]
    assert response.headers["X-Total-Count"] == str(len(SEED_TASKS))
    assert response.headers["X-Limit"] == "2"
    assert response.headers["X-Offset"] == "1"


def test_get_tasks_returns_the_requested_page(client, session_factory, user_id):
    """Offset should select the correct page of an ordered result set."""
    with session_factory() as session:
        session.add_all(
            Task(title=f"Extra task {index}", user_id=user_id)
            for index in range(22)
        )
        session.commit()

    response = client.get("/tasks", params={"limit": 10, "offset": 10})

    assert response.status_code == 200
    assert [task["id"] for task in response.json()] == list(range(11, 21))
    assert response.headers["X-Total-Count"] == "25"
    assert response.headers["X-Limit"] == "10"
    assert response.headers["X-Offset"] == "10"


@pytest.mark.parametrize(
    ("params", "field"),
    [
        ({"limit": 0}, "limit"),
        ({"limit": 101}, "limit"),
        ({"limit": -1}, "limit"),
        ({"limit": "not-an-integer"}, "limit"),
        ({"offset": -1}, "offset"),
        ({"offset": "not-an-integer"}, "offset"),
    ],
    ids=[
        "limit-zero",
        "limit-too-large",
        "limit-negative",
        "limit-not-integer",
        "offset-negative",
        "offset-not-integer",
    ],
)
def test_get_tasks_rejects_invalid_pagination(client, params, field):
    """limit and offset must satisfy their declared bounds."""
    response = client.get("/tasks", params=params)

    assert response.status_code == 422
    assert any(
        error["field"] == field
        for error in validation_error_fields(response)
    )


def test_get_tasks_returns_empty_page_for_out_of_range_offset(client):
    """An offset past the last row should be an empty page, not an error."""
    response = client.get("/tasks", params={"limit": 5, "offset": 100})

    assert response.status_code == 200
    assert response.json() == []
    assert response.headers["X-Total-Count"] == str(len(SEED_TASKS))
    assert response.headers["X-Limit"] == "5"
    assert response.headers["X-Offset"] == "100"


def test_pagination_headers_report_the_filtered_total(client):
    """X-Total-Count must count matching rows, not just the returned page."""
    client.post("/tasks", json={"title": "Finished one", "completed": True})
    client.post("/tasks", json={"title": "Finished two", "completed": True})

    response = client.get(
        "/tasks",
        params={"completed": "true", "limit": 1},
    )

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.headers["X-Total-Count"] == "2"
    assert response.headers["X-Limit"] == "1"
    assert response.headers["X-Offset"] == "0"


def test_get_tasks_searches_titles_case_insensitively(client):
    """search should match a substring regardless of letter case."""
    response = client.get("/tasks", params={"search": "fAsTaPi"})

    assert response.status_code == 200
    assert [task["id"] for task in response.json()] == [1]
    assert response.headers["X-Total-Count"] == "1"


def test_completed_filter_combines_with_title_search(client):
    """Search and completed filters must both narrow the same result set."""
    first = client.post(
        "/tasks",
        json={"title": "Learn SQL", "completed": True},
    ).json()
    second = client.post(
        "/tasks",
        json={"title": "learn docker", "completed": True},
    ).json()
    client.post("/tasks", json={"title": "Learn Testing", "completed": False})
    client.post("/tasks", json={"title": "Unrelated", "completed": True})

    page = client.get(
        "/tasks",
        params={"completed": "true", "search": "LEARN", "limit": 1},
    )
    full = client.get(
        "/tasks",
        params={"completed": "true", "search": "LEARN"},
    )

    assert page.status_code == full.status_code == 200
    assert [task["id"] for task in page.json()] == [first["id"]]
    assert [task["id"] for task in full.json()] == [first["id"], second["id"]]
    assert page.headers["X-Total-Count"] == "2"
    assert page.headers["X-Limit"] == "1"


def test_search_treats_like_wildcards_as_literal_text(client):
    """Percent and underscore in search must not act as SQL LIKE wildcards."""
    percent_task = client.post("/tasks", json={"title": "100% complete"}).json()
    underscore_task = client.post("/tasks", json={"title": "a_b task"}).json()

    percent_response = client.get("/tasks", params={"search": "%"})
    underscore_response = client.get("/tasks", params={"search": "_"})

    assert [task["id"] for task in percent_response.json()] == [
        percent_task["id"]
    ]
    assert [task["id"] for task in underscore_response.json()] == [
        underscore_task["id"]
    ]


@pytest.mark.parametrize(
    "value",
    ["", "x" * 101],
    ids=["empty", "too-long"],
)
def test_get_tasks_rejects_invalid_search(client, value):
    """Search must be a non-empty string no longer than a task title."""
    response = client.get("/tasks", params={"search": value})

    assert response.status_code == 422
    assert any(
        error["field"] == "search"
        for error in validation_error_fields(response)
    )


def test_sorting_is_applied_before_pagination(client):
    """A descending page should be ordered before limit and offset run."""
    response = client.get(
        "/tasks",
        params={"sort_by": "id", "sort_order": "desc", "limit": 2, "offset": 1},
    )

    assert response.status_code == 200
    assert [task["id"] for task in response.json()] == [2, 1]
    assert response.headers["X-Total-Count"] == str(len(SEED_TASKS))
    assert response.headers["X-Limit"] == "2"
    assert response.headers["X-Offset"] == "1"


def test_sorting_uses_id_as_a_stable_tiebreaker(client):
    """Rows with equal sort values must always come back in ascending ID order."""
    completed_ties = client.get(
        "/tasks",
        params={"sort_by": "completed", "sort_order": "desc"},
    )
    first = client.post("/tasks", json={"title": "Same title"}).json()
    second = client.post("/tasks", json={"title": "Same title"}).json()

    ascending = client.get(
        "/tasks",
        params={"sort_by": "title", "sort_order": "asc"},
    )
    descending = client.get(
        "/tasks",
        params={"sort_by": "title", "sort_order": "desc"},
    )

    assert [task["id"] for task in completed_ties.json()] == [1, 2, 3]
    expected_tie_order = [first["id"], second["id"]]
    for response in (ascending, descending):
        tied_ids = [
            task["id"]
            for task in response.json()
            if task["title"] == "Same title"
        ]
        assert tied_ids == expected_tie_order


def test_task_list_serializes_only_public_fields(client):
    """List items should expose the public schema without internal fields."""
    response = client.get("/tasks", params={"limit": 1})

    assert response.status_code == 200
    task = response.json()[0]
    assert set(task) == {
        "id",
        "title",
        "description",
        "status",
        "completed",
        "due_date",
        "created_at",
    }
    assert isinstance(task["created_at"], str)
    assert isinstance(datetime.fromisoformat(task["created_at"]), datetime)
    assert response.headers["X-Total-Count"] == str(len(SEED_TASKS))


def test_test_database_is_temporary_and_not_the_real_database(
    client, session_factory, tmp_path
):
    """The client fixture must use a temporary file, never taskflow.db."""
    with session_factory() as session:
        database_path = Path(session.get_bind().url.database).resolve()

    assert database_path != DATABASE_PATH.resolve()
    assert tmp_path.resolve() in database_path.parents
    assert get_db in main.app.dependency_overrides
    assert len(client.get("/tasks").json()) == len(SEED_TASKS)


def test_client_context_removes_the_dependency_override(session_factory, user_id):
    """The client helper must restore app state even when a test finishes."""
    assert get_db not in main.app.dependency_overrides

    with api_client(session_factory, user_id) as isolated_client:
        assert get_db in main.app.dependency_overrides
        assert isolated_client.get("/tasks").status_code == 200

    assert get_db not in main.app.dependency_overrides


def test_api_requests_do_not_modify_the_real_database(client):
    """API calls in tests must leave the development database untouched."""
    if not DATABASE_PATH.exists():
        pytest.skip("the local taskflow.db is not present")

    before = DATABASE_PATH.stat()
    response = client.post("/tasks", json={"title": "Temporary only"})
    after = DATABASE_PATH.stat()

    assert response.status_code == 201
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns


def test_create_task_returns_201(client):
    """Posting a valid task should create it with a server-assigned ID."""
    response = client.post(
        "/tasks",
        json={"title": "Write tests", "completed": True},
    )

    assert response.status_code == 201
    created = response.json()
    assert without_server_fields(created) == {
        "id": 4,
        "title": "Write tests",
        "completed": True,
    }
    assert "created_at" in created

    # The new task must also be visible when listing tasks.
    listed_tasks = client.get("/tasks").json()
    assert len(listed_tasks) == len(SEED_TASKS) + 1
    assert listed_tasks[-1] == created


def test_create_task_assigns_database_generated_created_at(
    client, session_factory
):
    """A newly created task must receive a current database timestamp."""
    before = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    response = client.post("/tasks", json={"title": "Timestamped task"})
    after = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    after += timedelta(seconds=1)

    assert response.status_code == 201
    created = response.json()
    created_at = datetime.fromisoformat(created["created_at"])
    assert before <= created_at <= after

    # The response and the stored row must expose the same timestamp.
    with session_factory() as session:
        stored = session.get(Task, created["id"])
        assert stored is not None
        assert stored.created_at == created_at


def test_task_responses_include_created_at(client):
    """Single-task and list responses must both expose a valid timestamp."""
    responses = [
        client.get("/tasks/1").json(),
        *client.get("/tasks").json(),
    ]

    for task in responses:
        assert "created_at" in task
        assert isinstance(task["created_at"], str)
        assert isinstance(datetime.fromisoformat(task["created_at"]), datetime)


def test_create_task_defaults_completed_to_false(client, session_factory):
    """Omitting completed must store false, not null or true."""
    response = client.post("/tasks", json={"title": "No completed field"})

    assert response.status_code == 201
    created = response.json()
    assert created["completed"] is False

    with session_factory() as session:
        stored = session.get(Task, created["id"])
        assert stored is not None
        assert stored.completed is False


def test_create_task_accepts_title_at_max_length(client):
    """Exactly 120 characters is valid; the limit must not be off by one."""
    title = "x" * 120

    response = client.post("/tasks", json={"title": title})

    assert response.status_code == 201
    assert response.json()["title"] == title


def test_client_cannot_set_server_generated_fields_on_create(client):
    """id and created_at supplied by a client must be ignored."""
    response = client.post(
        "/tasks",
        json={
            "id": 999,
            "title": "Server owns generated fields",
            "created_at": "2000-01-01T00:00:00",
        },
    )

    assert response.status_code == 201
    created = response.json()
    assert created["id"] == 4
    assert datetime.fromisoformat(created["created_at"]) > datetime(2000, 1, 1)


def test_client_cannot_set_server_generated_fields_on_update(client):
    """PATCH must not let a client change id or created_at."""
    before = client.get("/tasks/1").json()

    response = client.patch(
        "/tasks/1",
        json={"id": 99, "created_at": "2000-01-01T00:00:00"},
    )

    assert response.status_code == 200
    assert response.json() == before


@pytest.mark.parametrize(
    "payload",
    [{}, {"title": ""}],
    ids=["missing-title", "empty-title"],
)
def test_create_task_rejects_invalid_title(client, payload):
    """A missing or empty title should fail validation with 422."""
    response = client.post("/tasks", json=payload)

    assert response.status_code == 422
    assert len(client.get("/tasks").json()) == len(SEED_TASKS)


def test_create_task_rejects_whitespace_only_title(client):
    """A title containing only whitespace must not create a record."""
    response = client.post("/tasks", json={"title": " \t\n "})

    assert response.status_code == 422
    assert any(
        error["field"] == "title"
        for error in validation_error_fields(response)
    )
    assert [
        without_server_fields(task) for task in client.get("/tasks").json()
    ] == SEED_TASKS


@pytest.mark.parametrize(
    "payload",
    [
        {"title": 123},
        {"title": ["not", "a", "string"]},
        {"title": "Valid title", "completed": "definitely-not-a-boolean"},
        {"title": "Valid title", "completed": {"unexpected": True}},
    ],
    ids=["numeric-title", "list-title", "invalid-completed-string", "object-completed"],
)
def test_create_task_rejects_invalid_field_types(client, payload):
    """Fields with the wrong JSON types should fail without inserting rows."""
    response = client.post("/tasks", json=payload)

    assert response.status_code == 422
    assert [
        without_server_fields(task) for task in client.get("/tasks").json()
    ] == SEED_TASKS


def test_create_task_rejects_excessively_long_title(client):
    """A title over the 120-character limit should be rejected atomically."""
    response = client.post("/tasks", json={"title": "x" * 121})

    assert response.status_code == 422
    assert any(
        error["field"] == "title"
        for error in validation_error_fields(response)
    )
    assert [
        without_server_fields(task) for task in client.get("/tasks").json()
    ] == SEED_TASKS


def test_get_task_returns_existing_task(client):
    """Fetching a seeded task ID should return that task."""
    response = client.get("/tasks/2")

    assert response.status_code == 200
    assert without_server_fields(response.json()) == SEED_TASKS[1]


def test_get_task_returns_404_for_unknown_id(client):
    """Fetching an ID that does not exist should return 404."""
    response = client.get("/tasks/999")

    assert response.status_code == 404
    assert response.json() == {"detail": "Task not found"}


@pytest.mark.parametrize(
    "task_id",
    ["abc", "1.5", "1e2"],
    ids=["text", "float", "scientific-notation"],
)
def test_get_task_rejects_invalid_path_parameter(client, task_id):
    """Non-integer path values should fail path validation with 422."""
    response = client.get(f"/tasks/{task_id}")

    assert response.status_code == 422
    assert any(
        error["field"] == "task_id"
        for error in validation_error_fields(response)
    )


@pytest.mark.parametrize("task_id", [0, -1], ids=["zero", "negative"])
def test_get_task_returns_404_for_unassigned_ids(client, task_id):
    """Zero and negative integers are valid ints but never assigned IDs."""
    response = client.get(f"/tasks/{task_id}")

    assert response.status_code == 404
    assert response.json() == {"detail": "Task not found"}


def test_patch_task_updates_only_supplied_fields(client):
    """A partial update should change only the fields present in the body."""
    # Change only completed; title must stay the same.
    response = client.patch("/tasks/1", json={"completed": True})

    assert response.status_code == 200
    assert without_server_fields(response.json()) == {
        "id": 1,
        "title": "Learn FastAPI",
        "completed": True,
    }

    # Change only title; the previously updated completed value must persist.
    response = client.patch("/tasks/1", json={"title": "Learn FastAPI in depth"})

    assert response.status_code == 200
    assert without_server_fields(response.json()) == {
        "id": 1,
        "title": "Learn FastAPI in depth",
        "completed": True,
    }

    # Changes are persisted, and unrelated tasks are untouched.
    assert without_server_fields(client.get("/tasks/1").json()) == {
        "id": 1,
        "title": "Learn FastAPI in depth",
        "completed": True,
    }
    assert without_server_fields(client.get("/tasks/2").json()) == SEED_TASKS[1]


@pytest.mark.parametrize("field", ["title", "completed"])
def test_patch_task_rejects_explicit_null(client, field):
    """An explicit null must fail validation instead of clearing a field."""
    before = client.get("/tasks/1").json()

    response = client.patch("/tasks/1", json={field: None})

    assert response.status_code == 422
    errors = validation_error_fields(response)
    assert any(error["field"] == field for error in errors)
    # The rejected request must not change the task or any other task.
    assert client.get("/tasks/1").json() == before
    assert [
        without_server_fields(task) for task in client.get("/tasks").json()
    ] == SEED_TASKS


def test_patch_task_returns_404_for_unknown_id(client):
    """Patching a missing task should fail without touching existing rows."""
    before = client.get("/tasks").json()

    response = client.patch("/tasks/999", json={"completed": True})

    assert response.status_code == 404
    assert response.json() == {"detail": "Task not found"}
    assert client.get("/tasks").json() == before


def test_patch_task_with_empty_body_is_a_noop(client):
    """An empty partial update is valid and leaves the task unchanged."""
    before = client.get("/tasks/1").json()

    response = client.patch("/tasks/1", json={})

    assert response.status_code == 200
    assert response.json() == before
    assert client.get("/tasks/1").json() == before
    assert [
        without_server_fields(task) for task in client.get("/tasks").json()
    ] == SEED_TASKS


@pytest.mark.parametrize(
    "payload",
    [
        {"title": ""},
        {"title": "   "},
        {"title": "x" * 121},
        {"title": 123},
        {"completed": "definitely-not-a-boolean"},
    ],
    ids=["empty-title", "blank-title", "long-title", "numeric-title", "bad-completed"],
)
def test_patch_task_rejects_invalid_values_without_changing_data(client, payload):
    """Invalid patch values should return 422 and leave the row untouched."""
    before = client.get("/tasks/1").json()
    field = next(iter(payload))

    response = client.patch("/tasks/1", json=payload)

    assert response.status_code == 422
    assert any(
        error["field"] == field
        for error in validation_error_fields(response)
    )
    assert client.get("/tasks/1").json() == before
    assert [
        without_server_fields(task) for task in client.get("/tasks").json()
    ] == SEED_TASKS


def test_create_task_uses_unique_id_after_deletion(client):
    """Deleting a task must not cause the next created task to reuse an ID."""
    assert client.delete("/tasks/1").status_code == 204

    response = client.post("/tasks", json={"title": "Replacement task"})

    assert response.status_code == 201
    created = response.json()
    assert created["id"] == 4

    task_ids = [task["id"] for task in client.get("/tasks").json()]
    assert len(task_ids) == len(set(task_ids))


def test_create_task_does_not_reuse_highest_id(client):
    """AUTOINCREMENT prevents reuse even after deleting the highest ID."""
    assert client.delete("/tasks/2").status_code == 204

    response = client.post("/tasks", json={"title": "Another task"})

    assert response.status_code == 201
    assert response.json()["id"] == 4


def test_delete_task_returns_204_then_404(client):
    """Deleting a task should return 204; deleting it again should return 404."""
    response = client.delete("/tasks/1")

    assert response.status_code == 204
    assert response.content == b""
    assert client.get("/tasks/1").status_code == 404
    assert [task["id"] for task in client.get("/tasks").json()] == [2, 3]

    response = client.delete("/tasks/1")

    assert response.status_code == 404
    assert response.json() == {"detail": "Task not found"}


def test_delete_unknown_task_returns_404_without_changes(client):
    """Deleting an ID that was never assigned should not alter other tasks."""
    before = client.get("/tasks").json()

    response = client.delete("/tasks/999")

    assert response.status_code == 404
    assert response.json() == {"detail": "Task not found"}
    assert client.get("/tasks").json() == before


def test_duplicate_post_creates_two_separate_tasks(client):
    """POST is not idempotent: repeating a request creates another task."""
    payload = {"title": "Duplicate request", "completed": False}

    first = client.post("/tasks", json=payload)
    second = client.post("/tasks", json=payload)

    assert first.status_code == 201
    assert second.status_code == 201
    assert first.json()["id"] != second.json()["id"]
    assert first.json()["title"] == second.json()["title"] == payload["title"]

    listed = client.get("/tasks").json()
    assert len(listed) == len(SEED_TASKS) + 2
    assert [task["id"] for task in listed].count(first.json()["id"]) == 1
    assert [task["id"] for task in listed].count(second.json()["id"]) == 1


@pytest.mark.parametrize(
    "title",
    ["", "x" * 121],
    ids=["empty", "too-long"],
)
def test_database_rejects_invalid_title(session_factory, user_id, title):
    """The SQLite CHECK constraint must reject invalid data without the API."""
    with session_factory() as session:
        session.add(Task(title=title, user_id=user_id))
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

    with session_factory() as session:
        assert session.get(Task, 1) is None


def test_database_generates_defaults_for_completed_and_created_at(
    session_factory,
    user_id,
):
    """Raw inserts must receive the database defaults, not only ORM defaults."""
    with session_factory() as session:
        session.execute(
            text(
                "INSERT INTO tasks (title, user_id) "
                "VALUES ('Database defaults', :user_id)"
            ),
            {"user_id": user_id},
        )
        session.commit()

        task = session.scalars(select(Task)).one()
        assert task.completed is False
        assert isinstance(task.created_at, datetime)


def _track_rollbacks(monkeypatch):
    """Record Session.rollback calls while preserving the real behavior."""
    original_rollback = Session.rollback
    rollbacks = []

    def tracking_rollback(session):
        rollbacks.append(session)
        return original_rollback(session)

    monkeypatch.setattr(Session, "rollback", tracking_rollback)
    return rollbacks


def _force_commit_failure(monkeypatch):
    """Make the next commits fail and expose the rollback call log."""
    rollbacks = _track_rollbacks(monkeypatch)
    message = "simulated database failure"

    def failing_commit(session):
        raise SQLAlchemyError(message)

    monkeypatch.setattr(Session, "commit", failing_commit)
    return rollbacks, message


def test_create_commit_failure_returns_generic_500_and_rolls_back(
    client, monkeypatch
):
    """A failed insert commit must roll back and never report success."""
    rollbacks, message = _force_commit_failure(monkeypatch)

    response = client.post("/tasks", json={"title": "Must not persist"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Database operation failed"}
    assert message not in response.text
    assert rollbacks
    assert [
        without_server_fields(task) for task in client.get("/tasks").json()
    ] == SEED_TASKS


def test_patch_commit_failure_returns_generic_500_and_rolls_back(
    client, monkeypatch
):
    """A failed update commit must leave the original row unchanged."""
    before = client.get("/tasks/1").json()
    rollbacks, message = _force_commit_failure(monkeypatch)

    response = client.patch("/tasks/1", json={"title": "Must not persist"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Database operation failed"}
    assert message not in response.text
    assert rollbacks
    assert client.get("/tasks/1").json() == before


def test_delete_commit_failure_returns_generic_500_and_rolls_back(
    client, monkeypatch
):
    """A failed delete commit must leave the task retrievable."""
    before = client.get("/tasks/2").json()
    rollbacks, message = _force_commit_failure(monkeypatch)

    response = client.delete("/tasks/2")

    assert response.status_code == 500
    assert response.json() == {"detail": "Database operation failed"}
    assert message not in response.text
    assert rollbacks
    assert client.get("/tasks/2").json() == before


def test_read_failure_returns_generic_500_without_internals(client, monkeypatch):
    """An unexpected read error must be logged, rolled back, and hidden."""
    rollbacks = _track_rollbacks(monkeypatch)
    message = "simulated read failure"

    def failing_get(session, *args, **kwargs):
        raise SQLAlchemyError(message)

    monkeypatch.setattr(Session, "get", failing_get)

    response = client.get("/tasks/1")

    assert response.status_code == 500
    assert response.json() == {"detail": "Database operation failed"}
    assert message not in response.text
    assert rollbacks
