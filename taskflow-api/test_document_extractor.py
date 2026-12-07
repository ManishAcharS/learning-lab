"""Offline tests for the supported document text-extraction utility."""

import base64
from pathlib import Path

import pymupdf
import pytest

from document_extractor import (
    DocumentDecodeError,
    DocumentEmptyError,
    DocumentNotFoundError,
    DocumentTooLargeError,
    ExtractionStatus,
    InvalidPDFError,
    NoExtractableTextError,
    UnsupportedDocumentError,
    extract_document,
)

ONE_PIXEL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def write_text_file(path: Path, content: str) -> Path:
    """Write UTF-8 test content and return its path."""
    path.write_text(content, encoding="utf-8")
    return path


def write_text_pdf(path: Path, pages: list[str]) -> Path:
    """Create a small text-based PDF, one page per provided string."""
    pdf = pymupdf.open()
    try:
        for page_text in pages:
            page = pdf.new_page()
            if page_text:
                page.insert_text((72, 72), page_text)
        pdf.save(path)
    finally:
        pdf.close()
    return path


def write_image_only_pdf(path: Path) -> Path:
    """Create a one-page PDF containing an image and no text layer."""
    pdf = pymupdf.open()
    try:
        page = pdf.new_page()
        page.insert_image(page.rect, stream=ONE_PIXEL_PNG)
        pdf.save(path)
    finally:
        pdf.close()
    return path


def test_extracts_plain_text(tmp_path):
    content = "First line\nSecond line\n"
    path = write_text_file(tmp_path / "notes.txt", content)

    result = extract_document(path)

    assert result.text == content
    assert result.filename == "notes.txt"
    assert result.format.value == "txt"
    assert result.page_count is None
    assert result.status is ExtractionStatus.SUCCESS
    assert result.warnings == ()


def test_extracts_markdown_without_destroying_structure(tmp_path):
    content = (
        "# Release notes\n\n"
        "## Changes\n\n"
        "- Added extraction\n"
        "- Kept headings\n\n"
        "```text\nraw block\n```\n"
    )
    path = write_text_file(tmp_path / "notes.md", content)

    result = extract_document(path)

    assert result.text == content
    assert result.format.value == "md"
    assert result.page_count is None
    assert result.status is ExtractionStatus.SUCCESS


def test_extracts_every_page_from_a_text_based_pdf(tmp_path):
    path = write_text_pdf(tmp_path / "report.pdf", ["Page one text", "Page two text"])

    result = extract_document(path)

    assert "Page one text" in result.text
    assert "Page two text" in result.text
    assert result.filename == "report.pdf"
    assert result.format.value == "pdf"
    assert result.page_count == 2
    assert result.status is ExtractionStatus.SUCCESS
    assert result.warnings == ()


def test_pdf_with_a_blank_page_returns_a_warning(tmp_path):
    path = write_text_pdf(tmp_path / "mixed.pdf", ["Page one text", ""])

    result = extract_document(path)

    assert result.text == "Page one text"
    assert result.page_count == 2
    assert result.status is ExtractionStatus.PARTIAL
    assert len(result.warnings) == 1
    assert "1 of 2 pages" in result.warnings[0]
    assert "OCR" in result.warnings[0]


@pytest.mark.parametrize("suffix", [".txt", ".md", ".pdf"])
def test_empty_files_are_rejected(tmp_path, suffix):
    path = tmp_path / f"empty{suffix}"
    path.write_bytes(b"")

    with pytest.raises(DocumentEmptyError) as exc_info:
        extract_document(path)

    assert exc_info.value.code == "empty_document"


def test_whitespace_only_text_is_rejected(tmp_path):
    path = write_text_file(tmp_path / "blank.txt", "  \n\t\n")

    with pytest.raises(DocumentEmptyError):
        extract_document(path)


def test_unsupported_extension_is_rejected(tmp_path):
    path = write_text_file(tmp_path / "notes.docx", "not supported")

    with pytest.raises(UnsupportedDocumentError) as exc_info:
        extract_document(path)

    assert exc_info.value.code == "unsupported_format"
    assert ".docx" in str(exc_info.value)
    assert ".pdf" in str(exc_info.value)


def test_invalid_pdf_is_rejected(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.7\nthis is not a valid PDF")

    with pytest.raises(InvalidPDFError) as exc_info:
        extract_document(path)

    assert exc_info.value.code == "invalid_pdf"


def test_image_only_pdf_reports_the_ocr_limitation(tmp_path):
    path = write_image_only_pdf(tmp_path / "scan.pdf")

    with pytest.raises(NoExtractableTextError) as exc_info:
        extract_document(path)

    message = str(exc_info.value)
    assert exc_info.value.code == "no_extractable_text"
    assert "scanned" in message.lower()
    assert "OCR" in message


def test_missing_file_is_rejected(tmp_path):
    path = tmp_path / "missing.txt"

    with pytest.raises(DocumentNotFoundError) as exc_info:
        extract_document(path)

    assert exc_info.value.code == "not_found"
    assert "missing.txt" in str(exc_info.value)


def test_oversized_document_is_rejected(tmp_path):
    path = write_text_file(tmp_path / "large.txt", "0123456789")

    with pytest.raises(DocumentTooLargeError) as exc_info:
        extract_document(path, max_bytes=9)

    assert exc_info.value.code == "document_too_large"
    assert "limit 9 bytes" in str(exc_info.value)


def test_invalid_utf8_text_is_rejected(tmp_path):
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"\xff\xfe\x00")

    with pytest.raises(DocumentDecodeError) as exc_info:
        extract_document(path)

    assert exc_info.value.code == "invalid_encoding"
