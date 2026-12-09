"""Offline unit tests for reusable text normalization."""

import pytest

from text_normalization import normalize_text


def test_normalizes_crlf_and_cr_to_lf():
    assert normalize_text("Line one\r\nLine two\rLine three\n") == (
        "Line one\nLine two\nLine three"
    )


def test_strips_leading_and_trailing_whitespace():
    assert normalize_text("\n\t  padded text  \n\n") == "padded text"


def test_collapses_repeated_spaces_and_tabs_between_words():
    assert normalize_text("Hello   world\t\tagain\t \tnow") == (
        "Hello world again now"
    )


def test_preserves_leading_indentation_but_removes_trailing_whitespace():
    assert normalize_text("Heading\n   Indented   content   \n") == (
        "Heading\n   Indented content"
    )


def test_reduces_excessive_blank_lines_and_keeps_paragraphs():
    text = "First paragraph\n\n\n\n\nSecond paragraph\n\n\nThird paragraph"

    assert normalize_text(text) == (
        "First paragraph\n\nSecond paragraph\n\nThird paragraph"
    )


def test_whitespace_only_blank_lines_are_removed():
    assert normalize_text("First\n   \n\t\n\nSecond") == "First\n\nSecond"


def test_preserves_unicode_and_punctuation():
    text = "Café — 你好 👋\n“Quoted” (yes); end."

    assert normalize_text(text) == text


def test_removes_disallowed_control_characters():
    assert normalize_text("A\x00B\x07C\x1fD\x85E") == "ABCDE"


def test_removes_bidirectional_formatting_characters():
    assert normalize_text("abc\u202edef\u2066ghi\u200f") == "abcdefghi"


def test_preserves_fenced_code_block_whitespace():
    text = (
        "Before   text\n"
        "```python\n"
        "x  =  1\t# keep spacing\n"
        "```\n"
        "After   text"
    )

    assert normalize_text(text) == text.replace("Before   text", "Before text").replace(
        "After   text", "After text"
    )


def test_preserves_blank_lines_inside_fenced_code_blocks():
    text = "Before\n\n\n\nAfter\n```\nline 1\n\n\nline 2\n```"

    assert normalize_text(text) == (
        "Before\n\nAfter\n```\nline 1\n\n\nline 2\n```"
    )


def test_whitespace_only_input_returns_empty_string():
    assert normalize_text("  \r\n\t\n  ") == ""


def test_rejects_non_string_input():
    with pytest.raises(TypeError):
        normalize_text(b"not text")
