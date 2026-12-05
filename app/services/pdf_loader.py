"""
Text extraction from PDFs with pypdf, page by page.

Must run in a thread (asyncio.to_thread) when called from the event loop,
because extraction is heavy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

from pypdf import PdfReader


class PdfLoadError(Exception):
    """Failed to open or read the PDF, with a message the user can understand."""


@dataclass
class PageText:
    number: int  # 1-based
    text: str
    has_images: bool = False  # page has embedded images (figures or a scan)


def _open(path: Path) -> PdfReader:
    if not path.exists():
        raise PdfLoadError(f"File not found: {path}")
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise PdfLoadError("The PDF is corrupted or has an invalid format.") from exc
    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception as exc:
            raise PdfLoadError(
                "The PDF is password-protected. Remove the password before uploading."
            ) from exc
        if not decrypted:
            raise PdfLoadError(
                "The PDF is password-protected. Remove the password before uploading."
            )
    return reader


def _has_images(page) -> bool:
    """True if the page has embedded images. A read failure counts as 'no images'."""
    try:
        return len(page.images) > 0
    except Exception:
        return False


def extract_pages(path: Union[str, Path]) -> list[PageText]:
    """Extracts the text of each page. A page without text becomes an empty string."""
    reader = _open(Path(path))
    pages: list[PageText] = []
    try:
        for index, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                # an unreadable page does not break the whole document
                text = ""
            pages.append(PageText(number=index, text=text, has_images=_has_images(page)))
    except PdfLoadError:
        raise
    except Exception as exc:
        raise PdfLoadError("Could not read the PDF pages.") from exc
    return pages


def has_extractable_text(pages: list[PageText]) -> bool:
    """True if at least one page has text (the PDF is not fully scanned)."""
    return any(page.text.strip() for page in pages)
