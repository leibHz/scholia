"""Render PDF pages to PNG with pypdfium2 (no Poppler or other system binary).

A PageRenderer keeps one PDF open while several pages are rendered. Calls must
be sequential: the ingestion pipeline awaits each render before the next one.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Union


class RenderError(Exception):
    """The PDF could not be opened or a page could not be rendered."""


class PageRenderer:
    def __init__(self, path: Union[str, Path]) -> None:
        try:
            import pypdfium2 as pdfium
        except ImportError as exc:
            raise RenderError(
                "pypdfium2 não instalado. Rode: pip install pypdfium2"
            ) from exc
        try:
            self._doc = pdfium.PdfDocument(str(path))
        except Exception as exc:
            raise RenderError("PDF não pôde ser aberto para renderização") from exc

    def render_png(self, page_number: int, dpi: int) -> bytes:
        """Render one page (1-based) to PNG bytes at the given DPI."""
        try:
            page = self._doc[page_number - 1]
        except Exception as exc:
            raise RenderError(f"página {page_number} inexistente") from exc
        try:
            image = page.render(scale=dpi / 72).to_pil().convert("RGB")
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            return buffer.getvalue()
        except Exception as exc:
            raise RenderError(f"falha ao renderizar a página {page_number}") from exc
        finally:
            page.close()

    def close(self) -> None:
        self._doc.close()
