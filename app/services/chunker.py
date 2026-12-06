"""
Splitting text into chunks.

Chunks NEVER cross page boundaries: each chunk belongs to a single page, so the
citation [file.pdf, p. X] is exact. CHUNK_SIZE is measured in characters, and
smaller chunks give more precise searches for study questions.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Chunk:
    page: int      # 1-based page the text came from
    position: int  # order within the document (0-based)
    text: str


def split_page_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Splits the text of ONE page into pieces of at most chunk_size characters.

    Consecutive chunks share exactly `overlap` characters (when
    both are full size). Never produces an empty chunk or one made only of spaces.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    step = chunk_size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end]
        if piece.strip():  # never emit an empty chunk
            chunks.append(piece)
        if end >= len(text):
            break
        start += step
    return chunks


def chunk_pages(
    pages: list[tuple[int, str]], chunk_size: int, overlap: int
) -> list[Chunk]:
    """Chunks page by page: [(number, text), ...] -> ordered chunks."""
    chunks: list[Chunk] = []
    position = 0
    for page_number, page_text in pages:
        for piece in split_page_text(page_text, chunk_size, overlap):
            chunks.append(Chunk(page=page_number, position=position, text=piece))
            position += 1
    return chunks
