"""
Test helpers: a synthetic PDF generator and a deterministic fake embedding client.
"""

from __future__ import annotations

import zlib

import numpy as np

from app.services.embedding_client import normalize_vector
from app.services.embedding_profiles import get_profile


# ---------------------------------------------------------------------- #
# Minimal PDF generator (valid bytes, one page per list of lines)
# ---------------------------------------------------------------------- #

def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def make_pdf(pages: list[list[str]]) -> bytes:
    """Generates a PDF with selectable text. Each item is the list of lines of one page."""
    objects: list[bytes] = []
    count = len(pages)
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(count))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {count} >>".encode())

    for i, lines in enumerate(pages):
        page_num = 3 + 2 * i
        content_num = page_num + 1
        font_num = 3 + 2 * count
        parts = ["BT", "/F1 12 Tf", "72 720 Td", "14 TL"]
        for j, line in enumerate(lines):
            if j == 0:
                parts.append(f"({_escape(line)}) Tj")
            else:
                parts.append(f"T* ({_escape(line)}) Tj")
        parts.append("ET")
        stream = "\n".join(parts).encode("latin-1", "replace")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_num} 0 R >> >> /Contents {content_num} 0 R >>".encode()
        )
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"
        )
    objects.append(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj ".encode() + body + b"\nendobj\n"
    xref_position = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_position}\n%%EOF".encode()
    )
    return bytes(out)


# ---------------------------------------------------------------------- #
# Fake embedding client (deterministic)
# ---------------------------------------------------------------------- #

class FakeEmbeddingClient:
    """Deterministic vectors: a bag of words hashed with CRC32 (meaningful cosine similarity)."""

    def __init__(
        self,
        dims: int = 8,
        profile_name: str = "none",
        model: str = "fake-embedding",
        fail_on_texts_containing: str | None = None,
    ) -> None:
        self.dims = dims
        self.model = model
        self.profile = get_profile(profile_name, "task de teste")
        self.fail_on_texts_containing = fail_on_texts_containing
        self.calls: list[list[str]] = []

    def vector_for(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dims, dtype=np.float32)
        for word in text.lower().split():
            index = zlib.crc32(word.encode("utf-8")) % self.dims
            vector[index] += 1.0
        return vector

    async def embed_documents(self, texts, on_progress=None):
        self.calls.append(list(texts))
        if self.fail_on_texts_containing:
            for text in texts:
                if self.fail_on_texts_containing in text:
                    from app.services.embedding_client import EmbeddingProviderError

                    raise EmbeddingProviderError("Provedor de embeddings fora do ar (simulado).")
        if on_progress is not None:
            await on_progress(len(texts), len(texts))
        return [self.vector_for(t) for t in texts]

    async def embed_query(self, text):
        return self.vector_for(text)

    async def aclose(self):
        pass


def normalized_blob(client: FakeEmbeddingClient, text: str) -> bytes:
    return normalize_vector(client.vector_for(text)).tobytes()
