"""Extract plain text from supported document files.

This module is intentionally separate from the API routes and the Gemini
service. It accepts a local file path, validates the file and extension, and
returns a small result object. It does not upload, store, or send documents to a
model.

Supported formats:

- ``.txt``: decoded as UTF-8 text.
- ``.md``: decoded as UTF-8 text without rewriting headings or structure.
- ``.pdf``: text extracted from text-based PDF pages with PyMuPDF.

Scanned PDFs contain images rather than a text layer. OCR is not implemented, so
those files raise :class:`NoExtractableTextError` instead of returning an empty
successful result.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import pymupdf

DEFAULT_MAX_BYTES = 10 * 1024 * 1024


class DocumentFormat(str, Enum):
    """A supported document extension."""

    TXT = "txt"
    MD = "md"
    PDF = "pdf"


class ExtractionStatus(str, Enum):
    """The outcome of a successful extraction."""

    SUCCESS = "success"
    PARTIAL = "partial"


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    """The useful text and metadata from one supported document.

    ``page_count`` is set only for PDFs. ``warnings`` describes non-fatal
    limitations, such as PDF pages without a text layer. A partial result still
    contains text from at least one page.
    """

    text: str
    filename: str
    format: DocumentFormat
    page_count: int | None
    status: ExtractionStatus
    warnings: tuple[str, ...] = ()


class DocumentExtractionError(Exception):
    """Base class for safe, expected document-extraction failures."""

    code = "document_extraction_error"

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class UnsupportedDocumentError(DocumentExtractionError):
    """The file extension is not one of the supported formats."""

    code = "unsupported_format"


class DocumentNotFoundError(DocumentExtractionError):
    """The path does not point to an existing regular file."""

    code = "not_found"


class DocumentEmptyError(DocumentExtractionError):
    """The file has no bytes or no useful text."""

    code = "empty_document"


class DocumentTooLargeError(DocumentExtractionError):
    """The file exceeds the configured size limit."""

    code = "document_too_large"


class DocumentDecodeError(DocumentExtractionError):
    """A text or Markdown file is not valid UTF-8."""

    code = "invalid_encoding"


class DocumentReadError(DocumentExtractionError):
    """The file could not be read from disk."""

    code = "read_error"


class InvalidPDFError(DocumentExtractionError):
    """The PDF is corrupt, password-protected, or otherwise unreadable."""

    code = "invalid_pdf"


class NoExtractableTextError(DocumentExtractionError):
    """The PDF opened, but no page contains extractable text."""

    code = "no_extractable_text"


def _detect_format(path: Path) -> DocumentFormat:
    """Return the supported format for a path, or raise a safe error."""
    suffix = path.suffix.lower()
    try:
        return DocumentFormat(suffix.removeprefix("."))
    except ValueError:
        supported = ", ".join(f".{item.value}" for item in DocumentFormat)
        raise UnsupportedDocumentError(
            f"Unsupported document format '{suffix or '<none>'}'. "
            f"Supported formats: {supported}."
        ) from None


def _read_text(path: Path, document_format: DocumentFormat) -> ExtractedDocument:
    """Read a UTF-8 text or Markdown file without altering its structure."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise DocumentDecodeError(
            f"Document is not valid UTF-8: '{path.name}'."
        ) from None
    except OSError:
        raise DocumentReadError(
            f"Could not read document: '{path.name}'."
        ) from None

    if not text.strip():
        raise DocumentEmptyError(f"Document is empty: '{path.name}'.")

    return ExtractedDocument(
        text=text,
        filename=path.name,
        format=document_format,
        page_count=None,
        status=ExtractionStatus.SUCCESS,
    )


def _extract_pdf(path: Path) -> ExtractedDocument:
    """Extract text from every page of a text-based PDF."""
    try:
        pdf = pymupdf.open(path)
    except (pymupdf.FileDataError, OSError, RuntimeError, ValueError):
        raise InvalidPDFError(
            f"PDF could not be read: '{path.name}'. "
            "It may be corrupt, password-protected, or unsupported."
        ) from None

    try:
        if pdf.needs_pass:
            raise InvalidPDFError(
                f"PDF is password-protected and cannot be read: '{path.name}'."
            )

        page_count = pdf.page_count
        if page_count < 1:
            raise InvalidPDFError(f"PDF contains no pages: '{path.name}'.")

        useful_pages: list[str] = []
        empty_pages: list[int] = []
        for page_number, page in enumerate(pdf, start=1):
            try:
                page_text = page.get_text("text")
            except (pymupdf.FileDataError, RuntimeError, ValueError):
                raise InvalidPDFError(
                    f"PDF could not be read: '{path.name}'."
                ) from None

            cleaned = page_text.strip()
            if cleaned:
                useful_pages.append(cleaned)
            else:
                empty_pages.append(page_number)
    finally:
        pdf.close()

    if not useful_pages:
        raise NoExtractableTextError(
            f"No extractable text found in '{path.name}'. "
            "It may be a scanned image PDF; OCR is required but is not "
            "supported."
        )

    warnings: list[str] = []
    status = ExtractionStatus.SUCCESS
    if empty_pages:
        status = ExtractionStatus.PARTIAL
        pages = "page" if page_count == 1 else "pages"
        warnings.append(
            f"{len(empty_pages)} of {page_count} {pages} contained no "
            "extractable text. Scanned pages require OCR, which is not "
            "supported."
        )

    return ExtractedDocument(
        text="\n\n".join(useful_pages),
        filename=path.name,
        format=DocumentFormat.PDF,
        page_count=page_count,
        status=status,
        warnings=tuple(warnings),
    )


def extract_document(
    document_path: str | Path,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> ExtractedDocument:
    """Extract useful text from one local ``.txt``, ``.md``, or ``.pdf`` file.

    Args:
        document_path: Path to a local file.
        max_bytes: Maximum accepted file size. Defaults to 10 MiB.

    Raises:
        DocumentNotFoundError: The path is missing or is not a regular file.
        DocumentTooLargeError: The file exceeds ``max_bytes``.
        DocumentEmptyError: The file has no bytes or no useful text.
        UnsupportedDocumentError: The extension is not supported.
        DocumentDecodeError: A text file is not valid UTF-8.
        DocumentReadError: A text file could not be read.
        InvalidPDFError: The PDF is invalid, encrypted, or unreadable.
        NoExtractableTextError: The PDF has no text layer, so OCR would be
            required.
    """
    path = Path(document_path)

    try:
        if not path.is_file():
            raise DocumentNotFoundError(
                f"Document not found: '{path.name or path}'."
            )
        size = path.stat().st_size
    except OSError:
        raise DocumentReadError(
            f"Could not read document: '{path.name or path}'."
        ) from None

    if size == 0:
        raise DocumentEmptyError(f"Document is empty: '{path.name}'.")
    if size > max_bytes:
        raise DocumentTooLargeError(
            f"Document is too large: '{path.name}' "
            f"({size} bytes; limit {max_bytes} bytes)."
        )

    document_format = _detect_format(path)
    if document_format is DocumentFormat.PDF:
        return _extract_pdf(path)
    return _read_text(path, document_format)
