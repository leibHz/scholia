"""Page-by-page text extraction: pypdf first, OCR for pages without text, and an
optional vision model for figures or pages that OCR cannot read.

Every page ends with one text (or none) and a source label. Each chunk still
belongs to a single page, so citations like [file.pdf, p. 12] stay exact.

Failures in OCR or vision are per page and never abort the document, except
when no page ends up with text at all. The report stores what happened so the
interface can tell the user which pages are missing.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Optional, Union

from app.services.ocr import OcrEngine, OcrError
from app.services.page_plan import compose_page_text, needs_ocr, vision_mode
from app.services.pdf_loader import PageText
from app.services.rendering import PageRenderer, RenderError
from app.services.vision import VisionClient, VisionProviderError

log = logging.getLogger("scholia.extraction")

CONSECUTIVE_VISION_ERRORS_LIMIT = 3  # stops calling the vision model after this many failures in a row
MAX_WARNINGS = 5


@dataclass
class ExtractionResult:
    texts: list[tuple[int, str]]  # (page number, text) for pages that have some text
    report: dict


@dataclass
class _RunState:
    render_failed: bool = False
    consecutive_vision_errors: int = 0
    vision_stopped: bool = False


def _empty_report(total_pages: int) -> dict:
    return {
        "pages": total_pages,
        "from_text": 0,
        "from_ocr": 0,
        "from_vision": 0,
        "figures_described": 0,
        "vision_calls": 0,
        "ocr_errors": 0,
        "vision_errors": 0,
        "without_text": [],
        "warnings": [],
    }


def _warn(report: dict, message: str) -> None:
    if len(report["warnings"]) < MAX_WARNINGS:
        report["warnings"].append(message)


class PageExtractor:
    def __init__(
        self,
        *,
        ocr: Optional[OcrEngine] = None,
        vision: Optional[VisionClient] = None,
        ocr_enabled: bool = False,
        ocr_dpi: int = 200,
        vision_scope: str = "figures",
        vision_dpi: int = 150,
        vision_max_pages: int = 0,
    ) -> None:
        self.ocr = ocr
        self.vision = vision
        self.ocr_enabled = bool(ocr_enabled and ocr is not None)
        self.ocr_dpi = ocr_dpi
        self.vision_enabled = vision is not None
        self.vision_scope = vision_scope
        self.vision_dpi = vision_dpi
        self.vision_max_pages = vision_max_pages

    async def extract(
        self,
        source_path: Union[str, Path],
        pages: list[PageText],
        on_page: Optional[Callable[[int, int], Awaitable[None]]] = None,
    ) -> ExtractionResult:
        """Extracts every page. on_page(done, total) is awaited after each page, for progress."""
        report = _empty_report(len(pages))
        state = _RunState()
        texts: list[tuple[int, str]] = []
        renderer: Optional[PageRenderer] = None

        try:
            for position, page in enumerate(pages, start=1):
                text = page.text.strip()
                source = "text" if text else "none"
                if text:
                    report["from_text"] += 1

                if needs_ocr(bool(text), self.ocr_enabled):
                    renderer = await self._get_renderer(source_path, renderer, state, report)
                    if renderer is not None:
                        ocr_text = await self._ocr_page(renderer, page.number, report)
                        if ocr_text:
                            text, source = ocr_text, "ocr"
                            report["from_ocr"] += 1

                mode = vision_mode(source, page.has_images, self.vision_enabled, self.vision_scope)
                if mode is not None and not state.vision_stopped:
                    if self.vision_max_pages and report["vision_calls"] >= self.vision_max_pages:
                        state.vision_stopped = True
                        _warn(
                            report,
                            f"Limite de VISION_MAX_PAGES ({self.vision_max_pages}) atingido; "
                            "as páginas seguintes ficaram sem visão.",
                        )
                    else:
                        renderer = await self._get_renderer(source_path, renderer, state, report)
                        if renderer is not None:
                            described = await self._vision_page(
                                renderer, page.number, mode, report, state
                            )
                            if described and mode == "transcribe":
                                text, source = described, "vision"
                                report["from_vision"] += 1
                            elif described:
                                text = compose_page_text(text, described)
                                report["figures_described"] += 1

                if text:
                    texts.append((page.number, text))
                else:
                    report["without_text"].append(page.number)
                if on_page is not None:
                    await on_page(position, len(pages))
        finally:
            if renderer is not None:
                await asyncio.to_thread(renderer.close)

        return ExtractionResult(texts=texts, report=report)

    # ------------------------------------------------------------------ #

    async def _get_renderer(
        self,
        source_path: Union[str, Path],
        renderer: Optional[PageRenderer],
        state: _RunState,
        report: dict,
    ) -> Optional[PageRenderer]:
        """Open the PDF for rendering once; a failure disables OCR and vision for this document."""
        if renderer is not None or state.render_failed:
            return renderer
        try:
            return await asyncio.to_thread(PageRenderer, source_path)
        except RenderError as exc:
            state.render_failed = True
            _warn(report, f"Não foi possível renderizar o PDF ({exc}). OCR e visão foram ignorados.")
            return None

    async def _ocr_page(self, renderer: PageRenderer, number: int, report: dict) -> str:
        try:
            png = await asyncio.to_thread(renderer.render_png, number, self.ocr_dpi)
            return await asyncio.to_thread(self.ocr.recognize, png)
        except (RenderError, OcrError) as exc:
            report["ocr_errors"] += 1
            _warn(report, f"Página {number}: OCR falhou ({exc}).")
            return ""

    async def _vision_page(
        self,
        renderer: PageRenderer,
        number: int,
        mode: str,
        report: dict,
        state: _RunState,
    ) -> str:
        report["vision_calls"] += 1  # count attempts: attempts are what costs money
        try:
            png = await asyncio.to_thread(renderer.render_png, number, self.vision_dpi)
            described = await self.vision.describe(png, mode)
        except (RenderError, VisionProviderError) as exc:
            report["vision_errors"] += 1
            state.consecutive_vision_errors += 1
            _warn(report, f"Página {number}: modelo de visão falhou ({exc}).")
            if state.consecutive_vision_errors >= CONSECUTIVE_VISION_ERRORS_LIMIT:
                state.vision_stopped = True
                _warn(
                    report,
                    f"O modelo de visão falhou {CONSECUTIVE_VISION_ERRORS_LIMIT} vezes seguidas; "
                    "as páginas restantes ficaram sem visão.",
                )
            return ""
        state.consecutive_vision_errors = 0
        return described
