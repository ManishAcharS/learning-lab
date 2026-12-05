"""Tests for the browser client served by FastAPI.

These cover the static UI route, the assets it references, and the exact API
contracts the browser JavaScript uses (registration, form login, Bearer
authentication, task CRUD, and the authenticated AI request). No browser or
network access is required.
"""

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import main
from ai_service import AIAnswer, get_ai_service
from database import Base, get_db
from deps import JWT_SECRET_ENV_VAR
from security import create_access_token

TEST_SECRET = (
    "test-only-ui-secret-never-use-in-production-"
    "with-enough-length-for-hs256-tests"
)
TEST_EMAIL = "ui-user@example.com"
TEST_PASSWORD = "SuperSecretPassword123!"


class FakeAIService:
    """Deterministic stand-in for the provider-backed service."""

    def __init__(self, answer="1. Freeze scope. 2. Verify. 3. Ship."):
        self.answer = answer
        self.calls = []

    async def ask(self, prompt):
        self.calls.append(prompt)
        return AIAnswer(
            answer=self.answer,
            source_refs=[],
            uncertainty="",
        )


@pytest.fixture(autouse=True)
def configure_environment(monkeypatch):
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, TEST_SECRET)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    get_ai_service.cache_clear()
    yield
    get_ai_service.cache_clear()
    main.app.dependency_overrides.pop(get_ai_service, None)
    main.app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def session_factory(tmp_path):
    database = tmp_path / "test_ui.db"
    engine = create_engine(
        f"sqlite:///{database.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )
    try:
        yield factory
    finally:
        engine.dispose()


@pytest.fixture
def client(session_factory):
    def override_get_db():
        session = session_factory()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    main.app.dependency_overrides[get_db] = override_get_db
    test_client = TestClient(main.app)
    try:
        yield test_client
    finally:
        test_client.close()


@pytest.fixture
def fake_ai():
    service = FakeAIService()
    main.app.dependency_overrides[get_ai_service] = lambda: service
    return service


def login(client, email=TEST_EMAIL, password=TEST_PASSWORD):
    """Mirror the browser's form-urlencoded login request."""
    return client.post(
        "/auth/login",
        data={"username": email, "password": password},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )


def register(client, email=TEST_EMAIL, password=TEST_PASSWORD):
    return client.post(
        "/auth/register",
        json={"email": email, "password": password},
    )


# ---------------------------------------------------------------------------
# UI route and assets
# ---------------------------------------------------------------------------


def test_root_serves_the_browser_client(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    body = response.text
    assert '<div id="app-shell"' in body
    assert 'id="login-form"' in body
    assert 'id="register-form"' in body
    assert 'id="tasks-view"' in body
    assert 'id="task-form"' in body
    assert 'id="task-title"' in body
    assert 'id="task-description"' in body
    assert 'id="task-list"' in body
    assert 'id="nav-tasks"' in body
    assert 'id="nav-assistant"' in body
    assert 'id="assistant-view"' in body
    assert 'id="composer"' in body
    assert "/static/styles.css" in body
    assert "/static/app.js" in body


def test_task_dashboard_is_the_default_workspace(client):
    body = client.get("/").text

    assert 'id="nav-tasks" class="nav-item is-active"' in body
    assert (
        'id="assistant-view" class="assistant-view" '
        'aria-label="TaskFlow AI assistant" hidden'
    ) in body
    assert 'id="task-title"' in body
    assert 'maxlength="120"' in body
    assert 'id="task-description"' in body
    assert 'maxlength="2000"' in body


def test_task_dashboard_uses_existing_crud_contracts(client):
    javascript = client.get("/static/app.js").text

    assert "function loadTasks" in javascript
    assert "function handleTaskSubmit" in javascript
    assert "function toggleTask" in javascript
    assert "function deleteTask" in javascript
    assert "/tasks?limit=" in javascript
    assert "sort_by=id&sort_order=desc" in javascript
    assert 'method: "PATCH"' in javascript
    assert 'method: "DELETE"' in javascript
    assert "window.confirm" in javascript
    assert "setView(\"tasks\")" in javascript


def test_root_is_not_part_of_the_api_schema(client):
    schema = client.get("/openapi.json").json()

    assert "/" not in schema["paths"]
    for path in ("/health", "/auth/login", "/auth/register", "/ai/ask"):
        assert path in schema["paths"]


def test_docs_and_openapi_still_work(client):
    docs = client.get("/docs")
    schema = client.get("/openapi.json")

    assert docs.status_code == 200
    assert "swagger" in docs.text.lower()
    assert schema.status_code == 200
    assert schema.json()["info"]["title"] == "TaskFlow API"


def test_static_css_is_served(client):
    response = client.get("/static/styles.css")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/css")
    assert "--brand" in response.text


def test_static_javascript_is_served(client):
    response = client.get("/static/app.js")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/javascript")
    assert "sessionStorage" in response.text
    assert "Authorization" in response.text
    assert '"/ai/ask"' in response.text


def test_missing_static_asset_returns_404(client):
    response = client.get("/static/does-not-exist.js")

    assert response.status_code == 404


def test_ui_exposes_theme_and_browser_local_history_controls(client):
    body = client.get("/").text

    assert body.count("data-theme-toggle") == 2
    assert 'id="conversation-list"' in body
    assert 'id="new-chat"' in body
    assert "History is saved in this browser only." in body


def test_browser_client_uses_safe_markdown_and_local_history(client):
    javascript = client.get("/static/app.js").text

    assert "taskflow.ai.theme" in javascript
    assert "taskflow.ai.history.v1" in javascript
    assert "renderMarkdown" in javascript
    assert "decodeEntities" in javascript
    assert "deleteConversation" in javascript
    assert "function selectConversation" in javascript
    # Model text is never converted back into HTML.
    assert ".innerHTML =" not in javascript
    assert "insertAdjacentHTML" not in javascript
    assert "document.write" not in javascript


def test_styles_include_dark_theme_and_document_typography(client):
    stylesheet = client.get("/static/styles.css").text

    assert ':root[data-theme="dark"]' in stylesheet
    assert ".markdown" in stylesheet
    assert ".markdown pre" in stylesheet
    assert ".conversation-delete" in stylesheet
    assert ".tasks-view" in stylesheet
    assert ".task-card" in stylesheet
    assert ".task-checkbox" in stylesheet


def test_ui_assets_do_not_contain_provider_secrets_or_model_keys(client):
    combined = (
        client.get("/").text
        + client.get("/static/app.js").text
        + client.get("/static/styles.css").text
    )

    assert "GEMINI_API_KEY" not in combined
    assert "AIza" not in combined
    assert TEST_SECRET not in combined


# ---------------------------------------------------------------------------
# Browser flow contracts
# ---------------------------------------------------------------------------


def test_browser_registration_login_and_ai_flow(client, fake_ai):
    created = register(client)
    assert created.status_code == 201
    assert created.json()["email"] == TEST_EMAIL
    assert "password" not in created.text.lower()
    assert "hashed_password" not in created.text

    signed_in = login(client)
    assert signed_in.status_code == 200
    assert signed_in.json()["token_type"] == "bearer"
    token = signed_in.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    profile = client.get("/auth/me", headers=headers)
    assert profile.status_code == 200
    assert profile.json()["email"] == TEST_EMAIL

    answer = client.post(
        "/ai/ask",
        json={"prompt": "How should I plan the release?"},
        headers=headers,
    )
    assert answer.status_code == 200
    assert answer.json() == {
        "answer": fake_ai.answer,
        "source_refs": [],
        "uncertainty": "",
    }
    assert fake_ai.calls == ["How should I plan the release?"]


def test_duplicate_registration_matches_the_ui_message(client):
    register(client)

    duplicate = register(client)

    assert duplicate.status_code == 409
    assert duplicate.json() == {"detail": "Email already registered"}


def test_incorrect_password_returns_the_generic_login_error(client):
    register(client)

    response = login(client, password="WrongPassword123!")

    assert response.status_code == 401
    assert response.json() == {"detail": "Incorrect email or password"}
    assert response.headers["www-authenticate"] == "Bearer"


def test_invalid_bearer_token_returns_401(client):
    response = client.get(
        "/auth/me",
        headers={"Authorization": "Bearer not-a-real-token"},
    )

    assert response.status_code == 401
    assert response.json() == {"detail": "Could not validate credentials"}


def test_expired_bearer_token_returns_401(client):
    register(client)
    expired = create_access_token(
        "1",
        TEST_SECRET,
        expires_delta=timedelta(seconds=-1),
    )

    response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {expired}"},
    )

    assert response.status_code == 401


def test_ai_request_without_a_token_returns_401(client, fake_ai):
    response = client.post("/ai/ask", json={"prompt": "hello"})

    assert response.status_code == 401
    assert fake_ai.calls == []


def test_ai_validation_error_uses_the_documented_shape(client, fake_ai):
    register(client)
    token = login(client).json()["access_token"]

    response = client.post(
        "/ai/ask",
        json={"prompt": "   "},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "validation_error"
    assert isinstance(body["fields"], list) and body["fields"]
    assert fake_ai.calls == []
