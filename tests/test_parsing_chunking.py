import pytest

from app.chunking import chunk_pages
from app.parsing import Page, parse_file


def test_parse_txt_returns_pages(tmp_path):
    f = tmp_path / "note.txt"
    f.write_text("First paragraph.\n\nSecond paragraph.", encoding="utf-8")
    pages = parse_file(f, "note.txt")
    assert len(pages) == 1
    assert "Second paragraph." in pages[0].text


def test_long_txt_is_split_into_sections(tmp_path):
    f = tmp_path / "long.txt"
    f.write_text("\n\n".join(["word " * 200] * 10), encoding="utf-8")  # ~10k chars
    assert len(parse_file(f, "long.txt")) > 1


def test_unsupported_extension_raises(tmp_path):
    f = tmp_path / "image.png"
    f.write_bytes(b"123")
    with pytest.raises(ValueError, match="Unsupported"):
        parse_file(f, "image.png")


def test_empty_file_raises(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(ValueError, match="No extractable text"):
        parse_file(f, "empty.txt")


def test_chunks_keep_page_numbers_and_respect_size():
    pages = [Page(1, "alpha. " * 300), Page(2, "beta. " * 300)]
    chunks = chunk_pages(pages, chunk_size=300, chunk_overlap=50)
    assert {c["page"] for c in chunks} == {1, 2}
    assert all(len(c["text"]) <= 300 for c in chunks)
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_chunk_overlap_repeats_text():
    text = " ".join(f"w{i}" for i in range(400))
    chunks = chunk_pages([Page(1, text)], chunk_size=200, chunk_overlap=60)
    assert len(chunks) > 2
    first_words = chunks[1]["text"].split()[:3]
    assert all(word in chunks[0]["text"] for word in first_words)
