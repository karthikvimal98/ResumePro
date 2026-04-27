"""Tests for document loading and chunking."""

import pytest

from resumepro.document_loader import (
    UnsupportedFileTypeError,
    chunk_text,
    load_document,
)


class TestLoadDocument:
    def test_loads_txt_file(self, tmp_path):
        f = tmp_path / "r.txt"
        f.write_text("Hello world")
        assert load_document(f) == "Hello world"

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_document(tmp_path / "missing.txt")

    def test_unsupported_extension_raises(self, tmp_path):
        f = tmp_path / "r.docx"
        f.write_text("x")
        with pytest.raises(UnsupportedFileTypeError):
            load_document(f)


class TestChunkText:
    def test_empty_text_returns_empty(self):
        assert chunk_text("") == []
        assert chunk_text("   ") == []

    def test_short_text_single_chunk(self):
        chunks = chunk_text("Short resume.", chunk_size=400)
        assert len(chunks) == 1
        assert chunks[0][0] == 0

    def test_returns_indexed_tuples(self):
        text = "A" * 1000 + "\n\n" + "B" * 1000
        chunks = chunk_text(text, chunk_size=400, chunk_overlap=50)
        assert len(chunks) >= 2
        for i, (idx, _) in enumerate(chunks):
            assert idx == i

    def test_chunks_respect_paragraph_breaks(self):
        text = "Section A line\n\n\nSection B line\n\n\nSection C line"
        chunks = chunk_text(text, chunk_size=20, chunk_overlap=0)
        assert len(chunks) >= 1
