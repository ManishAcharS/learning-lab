"""Offline tests for deterministic text chunking."""

import pytest

from text_chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    TextChunk,
    chunk_text,
)

DOCUMENT_ID = "doc-1234"


def assert_chunk_contract(chunks, *, document_id=DOCUMENT_ID, chunk_size=1000):
    """Assert the shared invariants every chunk list must satisfy."""
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert isinstance(chunk, TextChunk)
        assert chunk.document_id == document_id
        assert chunk.text
        assert chunk.text.strip()
        assert len(chunk.text) <= chunk_size


def test_empty_text_returns_no_chunks():
    assert chunk_text("", DOCUMENT_ID) == []


def test_whitespace_only_text_returns_no_chunks():
    assert chunk_text(" \n\t\r\n  ", DOCUMENT_ID) == []


def test_text_shorter_than_one_chunk_is_one_chunk():
    text = "A short document."

    chunks = chunk_text(text, DOCUMENT_ID, chunk_size=100, overlap=10)

    assert chunks == [TextChunk(DOCUMENT_ID, 0, text)]


def test_exact_chunk_size_is_one_chunk():
    text = "x" * 25

    chunks = chunk_text(text, DOCUMENT_ID, chunk_size=25, overlap=0)

    assert [chunk.text for chunk in chunks] == [text]


def test_multiple_chunks_have_sequential_indices_and_identifiers():
    text = "word " * 40

    chunks = chunk_text(text, DOCUMENT_ID, chunk_size=40, overlap=0)

    assert len(chunks) > 1
    assert_chunk_contract(chunks, chunk_size=40)
    assert "".join(chunk.text for chunk in chunks) == text


def test_non_overlapping_chunks_cover_the_input_without_gaps():
    text = "First sentence. Second sentence. Third sentence. Fourth sentence."

    chunks = chunk_text(text, DOCUMENT_ID, chunk_size=30, overlap=0)

    assert len(chunks) > 1
    assert "".join(chunk.text for chunk in chunks) == text


def test_overlap_is_repeated_between_adjacent_chunks():
    text = "abcdefghijklmnopqrstuvwxyz" * 5

    chunks = chunk_text(text, DOCUMENT_ID, chunk_size=40, overlap=10)

    assert len(chunks) > 1
    assert_chunk_contract(chunks, chunk_size=40)
    for previous, current in zip(chunks, chunks[1:]):
        assert current.text.startswith(previous.text[-10:])


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (10, 0),
        (10, 3),
        (25, 5),
        (50, 0),
        (50, 49),
    ],
)
def test_configurable_sizes_and_overlaps(chunk_size, overlap):
    text = (
        "Paragraph one has several words. Paragraph one ends here.\n\n"
        "Paragraph two also has words! Does it end here? Yes.\n\n"
        "Paragraph three is the final paragraph."
    )

    chunks = chunk_text(
        text,
        DOCUMENT_ID,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    assert_chunk_contract(chunks, chunk_size=chunk_size)
    assert chunks
    assert chunks[0].text in text
    assert text.startswith(chunks[0].text)
    assert text.endswith(chunks[-1].text)
    for previous, current in zip(chunks, chunks[1:]):
        if overlap:
            assert current.text.startswith(previous.text[-overlap:])


def test_defaults_are_available_and_valid():
    assert DEFAULT_CHUNK_SIZE > 0
    assert 0 <= DEFAULT_OVERLAP < DEFAULT_CHUNK_SIZE

    chunks = chunk_text("Default settings work.", DOCUMENT_ID)

    assert chunks == [TextChunk(DOCUMENT_ID, 0, "Default settings work.")]


@pytest.mark.parametrize("chunk_size", [0, -1, 1.5, True, "10"])
def test_invalid_chunk_size_is_rejected(chunk_size):
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_text("Some text.", DOCUMENT_ID, chunk_size=chunk_size)


@pytest.mark.parametrize("overlap", [-1, 1.5, True, "1"])
def test_invalid_overlap_is_rejected(overlap):
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("Some text.", DOCUMENT_ID, chunk_size=10, overlap=overlap)


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError, match="smaller than chunk_size"):
        chunk_text("Some text.", DOCUMENT_ID, chunk_size=10, overlap=10)

    with pytest.raises(ValueError, match="smaller than chunk_size"):
        chunk_text("Some text.", DOCUMENT_ID, chunk_size=10, overlap=11)


def test_unicode_text_is_chunked_by_characters():
    text = "你好世界。这是第二句话。Café déjà vu 👋 works too. Done."

    chunks = chunk_text(text, DOCUMENT_ID, chunk_size=16, overlap=3)

    assert len(chunks) > 1
    assert_chunk_contract(chunks, chunk_size=16)
    assert "你好世界。" in "".join(chunk.text for chunk in chunks)
    assert "Café" in "".join(chunk.text for chunk in chunks)
    assert "👋" in "".join(chunk.text for chunk in chunks)
    for previous, current in zip(chunks, chunks[1:]):
        assert current.text.startswith(previous.text[-3:])


def test_prefers_paragraph_boundaries():
    text = (
        "First paragraph has words.\n\n"
        "Second paragraph has words.\n\n"
        "Third paragraph is last."
    )

    chunks = chunk_text(text, DOCUMENT_ID, chunk_size=40, overlap=0)

    assert len(chunks) == 3
    assert chunks[0].text == "First paragraph has words.\n\n"
    assert chunks[1].text == "Second paragraph has words.\n\n"
    assert chunks[2].text == "Third paragraph is last."


def test_prefers_sentence_boundaries():
    text = "One short sentence. Two short sentence. Three."

    chunks = chunk_text(text, DOCUMENT_ID, chunk_size=22, overlap=0)

    assert chunks[0].text == "One short sentence. "
    assert chunks[1].text == "Two short sentence. "
    assert chunks[2].text == "Three."


def test_prefers_cjk_sentence_boundaries():
    text = "第一句话。第二句话。第三句话。"

    chunks = chunk_text(text, DOCUMENT_ID, chunk_size=7, overlap=0)

    assert chunks[0].text == "第一句话。"
    assert chunks[1].text == "第二句话。"


def test_chunking_is_deterministic():
    text = "Deterministic text. " * 20

    first = chunk_text(text, DOCUMENT_ID, chunk_size=35, overlap=7)
    second = chunk_text(text, DOCUMENT_ID, chunk_size=35, overlap=7)

    assert first == second
