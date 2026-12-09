"""Offline tests for POST /documents/upload.

Every test uses an isolated temporary SQLite database and generates its own
document bytes. No test makes a network call or writes to a permanent upload
directory.
"""

import base64

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import main
from database import Base, get_db
from deps import JWT_SECRET_ENV_VAR
from models import User
from security import create_access_token, hash_password

TEST_SECRET = (
    "test-only-upload-secret-never-use-in-production-"
    "with-enough-length-for-hs256-tests"
)
TEST_EMAIL = "uploader@example.com"
TEST_PASSWORD = "SuperSecretPassword123!"
UPLOAD_URL = "/documents/upload"
ONE_PIXEL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


@pytest.fixture(autouse=True)
def configure_jwt_secret(monkeypatch):
    """Provide a test signing key without relying on real credentials."""
    monkeypatch.setenv(JWT_SECRET_ENV_VAR, TEST_SECRET)


@pytest.fixture
def session_factory(tmp_path):
    """Create an isolated temporary SQLite database for upload tests."""
    test_database = tmp_path / "test_document_upload.db"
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
def client(session_factory):
    """Test client backed by the fixture's temporary database."""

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
        main.app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def user(session_factory):
    """Insert a registered user and return it detached from the session."""
    with session_factory() as session:
        account = User(
            email=TEST_EMAIL,
            hashed_password=hash_password(TEST_PASSWORD),
        )
        session.add(account)
        session.commit()
        session.refresh(account)
        session.expunge(account)
        return account


@pytest.fixture
def auth_headers(user):
    """Return a valid Bearer header for the fixture user."""
    token = create_access_token(str(user.id), TEST_SECRET)
    return {"Authorization": f"Bearer {token}"}


def text_pdf_bytes(*page_texts: str) -> bytes:
    """Build a small text-based PDF entirely in memory."""
    pdf = pymupdf.open()
    try:
        for page_text in page_texts:
            page = pdf.new_page()
            if page_text:
                page.insert_text((72, 72), page_text)
        return pdf.tobytes()
    finally:
        pdf.close()


def image_only_pdf_bytes() -> bytes:
    """Build a one-page PDF with an image and no text layer."""
    pdf = pymupdf.open()
    try:
        page = pdf.new_page()
        page.insert_image(page.rect, stream=ONE_PIXEL_PNG)
        return pdf.tobytes()
    finally:
        pdf.close()


def upload(client, headers, *, name, data, content_type):
    """Post one multipart file to the upload endpoint."""
    return client.post(
        UPLOAD_URL,
        headers=headers,
        files={"file": (name, data, content_type)},
    )


def test_valid_plain_text_upload(client, auth_headers):
    data = b"First line\nSecond line\n"
    response = upload(
        client,
        auth_headers,
        name="notes.txt",
        data=data,
        content_type="text/plain",
    )

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "notes.txt"
    assert body["format"] == "txt"
    assert body["status"] == "uploaded"
    assert body["extraction_status"] == "success"
    assert body["size_bytes"] == len(data)
    assert body["page_count"] is None
    assert body["warnings"] == []
    assert body["text"] == "First line\nSecond line"
    assert isinstance(body["id"], str) and body["id"]


def test_valid_markdown_upload(client, auth_headers):
    content = b"# Release notes\n\n- Keep headings\n- Keep lists\n"

    response = upload(
        client,
        auth_headers,
        name="notes.md",
        data=content,
        content_type="text/markdown",
    )

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "notes.md"
    assert body["format"] == "md"
    assert body["status"] == "uploaded"
    assert body["extraction_status"] == "success"
    assert body["size_bytes"] == len(content)
    assert body["text"] == "# Release notes\n\n- Keep headings\n- Keep lists"


def test_upload_returns_normalized_text(client, auth_headers):
    data = b"  Hello\t\tworld  \r\n\r\n\r\n\r\nSecond   paragraph\r\n"

    response = upload(
        client,
        auth_headers,
        name="messy.txt",
        data=data,
        content_type="text/plain",
    )

    assert response.status_code == 200
    assert response.json()["text"] == "Hello world\n\nSecond paragraph"


def test_valid_text_based_pdf_upload(client, auth_headers):
    data = text_pdf_bytes("Page one text", "Page two text")

    response = upload(
        client,
        auth_headers,
        name="report.pdf",
        data=data,
        content_type="application/pdf",
    )

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "report.pdf"
    assert body["format"] == "pdf"
    assert body["status"] == "uploaded"
    assert body["extraction_status"] == "success"
    assert body["page_count"] == 2
    assert body["size_bytes"] == len(data)
    assert body["text"] == "Page one text\n\nPage two text"


def test_image_only_pdf_reports_no_extractable_text(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        name="scan.pdf",
        data=image_only_pdf_bytes(),
        content_type="application/pdf",
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "no extractable text" in detail
    assert "OCR" in detail


def test_control_only_text_is_rejected_after_normalization(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        name="controls.txt",
        data=b"\x01\x02\x03",
        content_type="text/plain",
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "The uploaded document contains no usable text."
    }


def test_missing_upload_is_rejected(client, auth_headers):
    response = client.post(UPLOAD_URL, headers=auth_headers)

    assert response.status_code == 400
    assert response.json() == {"detail": "No file was uploaded."}


def test_empty_upload_is_rejected(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        name="empty.txt",
        data=b"",
        content_type="text/plain",
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "The uploaded file is empty."}


def test_empty_filename_is_rejected(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        name="",
        data=b"content",
        content_type="text/plain",
    )

    # The multipart parser cannot represent an unnamed file part as UploadFile,
    # so validation rejects it before the endpoint runs. The shared error shape
    # is used and no filename or path is echoed back.
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"
    assert "content" not in response.text


def test_unsupported_extension_is_rejected(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        name="notes.docx",
        data=b"not supported",
        content_type="text/plain",
    )

    assert response.status_code == 415
    detail = response.json()["detail"]
    assert ".txt" in detail and ".md" in detail and ".pdf" in detail


def test_mismatched_media_type_is_rejected(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        name="report.pdf",
        data=text_pdf_bytes("Hello"),
        content_type="text/plain",
    )

    assert response.status_code == 415
    assert response.json() == {
        "detail": "The declared media type is not supported for this file type."
    }


def test_oversized_upload_is_rejected_without_reading_further(
    client, auth_headers, monkeypatch
):
    monkeypatch.setenv("TASKFLOW_DOCUMENT_MAX_BYTES", "16")

    response = upload(
        client,
        auth_headers,
        name="large.txt",
        data=b"x" * 17,
        content_type="text/plain",
    )

    assert response.status_code == 413
    assert "16-byte upload limit" in response.json()["detail"]


def test_path_traversal_filename_is_reduced_to_a_safe_display_name(
    client, auth_headers
):
    response = upload(
        client,
        auth_headers,
        name="../../evil.txt",
        data=b"safe content",
        content_type="text/plain",
    )

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "evil.txt"
    assert "/" not in body["filename"]
    assert "\\" not in body["filename"]
    assert ".." not in body["filename"]
    assert "taskflow-upload-" not in response.text


def test_unauthenticated_upload_is_rejected(client):
    response = upload(
        client,
        {},
        name="notes.txt",
        data=b"content",
        content_type="text/plain",
    )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {"detail": "Could not validate credentials"}


def test_invalid_pdf_content_is_rejected(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        name="broken.pdf",
        data=b"%PDF-1.7\nthis is not a real PDF",
        content_type="application/pdf",
    )

    assert response.status_code == 422
    assert "invalid or contains no extractable text" in response.json()["detail"]


def test_non_pdf_content_with_pdf_extension_is_rejected(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        name="fake.pdf",
        data=b"just text",
        content_type="application/pdf",
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "The uploaded file is not a valid PDF."}


def test_invalid_utf8_text_is_rejected(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        name="bad.txt",
        data=b"\xff\xfeA",
        content_type="text/plain",
    )

    assert response.status_code == 422
    assert "invalid or contains no extractable text" in response.json()["detail"]


def test_binary_text_upload_is_rejected(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        name="binary.txt",
        data=b"text\x00more",
        content_type="text/plain",
    )

    assert response.status_code == 422
    assert response.json() == {
        "detail": "The uploaded text file contains binary data."
    }
