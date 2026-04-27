"""Document loading and chunking for resume inputs.

Supports:
- .txt files (direct read)
- .pdf files (via pypdf, falls back gracefully if unavailable)

Chunking uses LangChain's RecursiveCharacterTextSplitter so chunk
boundaries respect paragraph and sentence breaks — critical for keeping
section labels coherent.
"""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class UnsupportedFileTypeError(ValueError):
    """Raised when an input file extension is not supported."""


def load_document(path: str | Path) -> str:
    """Load a resume file and return raw text.

    Args:
        path: Path to a .txt or .pdf file.

    Returns:
        Plain text content.

    Raises:
        FileNotFoundError: If the file does not exist.
        UnsupportedFileTypeError: For unsupported extensions.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Resume file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".txt":
        return path.read_text(encoding="utf-8")
    if ext == ".pdf":
        return _load_pdf(path)
    raise UnsupportedFileTypeError(
        f"Unsupported file type: {ext}. Supported: .txt, .pdf"
    )


def _load_pdf(path: Path) -> str:
    """Extract text from a PDF using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover - depends on optional install
        raise ImportError(
            "pypdf is required for PDF support. Install with: pip install pypdf"
        ) from e

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n\n".join(pages)
    if not text.strip():
        logger.warning("PDF %s produced empty text — may be image-based", path.name)
    return text


def chunk_text(
    text: str,
    chunk_size: int = 1500,
    chunk_overlap: int = 150,
) -> list[tuple[int, str]]:
    """Split text into overlapping chunks suitable for LLM section labeling.

    Args:
        text: The full document text.
        chunk_size: Target characters per chunk.
        chunk_overlap: Characters of overlap between adjacent chunks.

    Returns:
        List of (chunk_index, chunk_text) tuples.
    """
    if not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n\n", "\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_text(text)
    return list(enumerate(chunks))
