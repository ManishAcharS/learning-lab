"""Safe validation for authenticated document uploads.

The upload endpoint accepts one ``UploadFile``. Filenames and declared media
types are untrusted, so this module:

- reduces the filename to a safe display name and never uses it as a path;
- requires the extension and declared media type to agree;
- reads the body in bounded chunks and rejects oversized uploads;
- checks practical content signatures before extraction;
- delegates text validation to :mod:`document_extractor`.

Extraction runs entirely on in-memory bytes. Nothing is written to disk or
persisted, so there is no upload store to secure or clean up.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile

from document_extractor import (
    DocumentDecodeError,
    DocumentEmptyError,
    DocumentExtractionError,
    DocumentFormat,
    DocumentTooLargeError,
    InvalidPDFError,
    NoExtractableTextError,
    UnsupportedDocumentError,
    extract_document_bytes,
)
from text_normalization import normalize_text

DEFAULT_MAX_BYTES = 5 * 1024 * 1024
MAX_BYTES_ENV_VAR = "TASKFLOW_DOCUMENT_MAX_BYTES"
CHUNK_SIZE = 64 * 1024
MAX_DISPLAY_NAME_LENGTH = 255

SUPPORTED_EXTENSIONS = ".txt, .md, .pdf"

# A browser normally sends the canonical type, but plain-text editors and some
# clients label Markdown as text/plain, which is still consistent with its
# content. Parameters such as ``; charset=utf-8`` are ignored.
ALLOWED_MEDIA_TYPES: dict[DocumentFormat, frozenset[str]] = {
    DocumentFormat.TXT: frozenset({"text/plain"}),
    DocumentFormat.MD: frozenset(
        {"text/markdown", "text/x-markdown", "text/plain"}
    ),
    DocumentFormat.PDF: frozenset({"application/pdf"}),
}


class DocumentUploadError(Exception):
    """An expected upload rejection that maps to a safe HTTP response."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class DocumentUpload:
    """Validated metadata and normalized text for one received document."""

    id: str
    filename: str
    format: DocumentFormat
    status: str
    extraction_status: str
    size_bytes: int
    page_count: int | None
    warnings: tuple[str, ...]
    text: str


def max_upload_bytes() -> int:
    """Return the configured size limit, falling back to the safe default.

    ``TASKFLOW_DOCUMENT_MAX_BYTES`` may raise or lower the limit for a
    deployment. Invalid, blank, or non-positive values keep the 5 MiB default
    instead of disabling the limit.
    """
    raw = os.getenv(MAX_BYTES_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_MAX_BYTES
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_BYTES
    return value if value > 0 else DEFAULT_MAX_BYTES


def sanitize_display_filename(filename: str | None) -> str:
    """Return a safe display name from an untrusted upload filename.

    Both POSIX and Windows separators are removed, along with control
    characters. The result is for the response body only; it is never joined to
    a filesystem path. Path traversal input therefore collapses to its final
    component instead of escaping a directory.
    """
    if filename is None or not filename.strip():
        raise DocumentUploadError(400, "The uploaded file must have a name.")

    candidate = filename.replace("\\", "/").rsplit("/", 1)[-1]
    candidate = "".join(char for char in candidate if char.isprintable())
    candidate = candidate.strip()

    if not candidate or candidate in {".", ".."}:
        raise DocumentUploadError(400, "The uploaded file must have a name.")
    if len(candidate) > MAX_DISPLAY_NAME_LENGTH:
        # Keep the end so the extension survives truncation.
        candidate = candidate[-MAX_DISPLAY_NAME_LENGTH:]
    return candidate


def detect_format(display_name: str) -> DocumentFormat:
    """Return the format implied by the display name's extension."""
    suffix = Path(display_name).suffix.lower()
    try:
        return DocumentFormat(suffix.removeprefix("."))
    except ValueError:
        raise DocumentUploadError(
            415,
            f"Unsupported file type. Allowed extensions: {SUPPORTED_EXTENSIONS}.",
        ) from None


def validate_media_type(
    content_type: str | None,
    document_format: DocumentFormat,
) -> None:
    """Require the declared media type to be consistent with the extension."""
    media_type = (content_type or "").split(";", 1)[0].strip().lower()
    if media_type not in ALLOWED_MEDIA_TYPES[document_format]:
        raise DocumentUploadError(
            415,
            "The declared media type is not supported for this file type.",
        )


def validate_content_signature(
    data: bytes,
    document_format: DocumentFormat,
) -> None:
    """Check cheap content signals before invoking the extractor.

    Text formats must not contain NUL bytes, and a PDF must begin with the PDF
    header. The extractor performs the deeper validation (UTF-8 decoding,
    page parsing, and text-layer checks).
    """
    if document_format is DocumentFormat.PDF:
        if not data.startswith(b"%PDF-"):
            raise DocumentUploadError(422, "The uploaded file is not a valid PDF.")
        return

    if b"\x00" in data:
        raise DocumentUploadError(
            422, "The uploaded text file contains binary data."
        )


async def read_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload in chunks, rejecting it as soon as it exceeds the limit."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise DocumentUploadError(
                413,
                f"File exceeds the {max_bytes}-byte upload limit.",
            )
        chunks.append(chunk)

    if total == 0:
        raise DocumentUploadError(400, "The uploaded file is empty.")
    return b"".join(chunks)


def extract_bytes(
    data: bytes,
    document_format: DocumentFormat,
    max_bytes: int,
):
    """Validate bytes with the existing extractor without any filesystem use."""
    try:
        return extract_document_bytes(
            data,
            filename=f"upload.{document_format.value}",
            max_bytes=max_bytes,
        )
    except DocumentTooLargeError:
        raise DocumentUploadError(
            413,
            f"File exceeds the {max_bytes}-byte upload limit.",
        ) from None
    except DocumentEmptyError:
        raise DocumentUploadError(400, "The uploaded file is empty.") from None
    except UnsupportedDocumentError:
        raise DocumentUploadError(
            415,
            f"Unsupported file type. Allowed extensions: {SUPPORTED_EXTENSIONS}.",
        ) from None
    except (DocumentDecodeError, InvalidPDFError, NoExtractableTextError):
        raise DocumentUploadError(
            422,
            "The file content is invalid or contains no extractable text. "
            "Scanned PDFs require OCR, which is not supported.",
        ) from None
    except DocumentExtractionError:
        raise DocumentUploadError(
            422, "The uploaded document could not be read."
        ) from None


async def process_upload(upload: UploadFile) -> DocumentUpload:
    """Validate one upload end to end and return safe response metadata."""
    display_name = sanitize_display_filename(upload.filename)
    document_format = detect_format(display_name)
    validate_media_type(upload.content_type, document_format)

    limit = max_upload_bytes()
    data = await read_bounded(upload, limit)
    validate_content_signature(data, document_format)
    extracted = extract_bytes(data, document_format, limit)
    text = normalize_text(extracted.text)

    if not text:
        raise DocumentUploadError(
            400, "The uploaded document contains no usable text."
        )

    return DocumentUpload(
        id=uuid.uuid4().hex,
        filename=display_name,
        format=document_format,
        status="uploaded",
        extraction_status=extracted.status.value,
        size_bytes=len(data),
        page_count=extracted.page_count,
        warnings=extracted.warnings,
        text=text,
    )
