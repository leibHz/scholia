"""Decisions taken page by page: whether to run OCR and whether to call the vision model.

Kept as pure functions so the economy rules can be tested without any model.
"""

from __future__ import annotations

from typing import Literal, Optional

VisionMode = Literal["figures", "transcribe"]


def needs_ocr(has_text: bool, ocr_enabled: bool) -> bool:
    """OCR only runs on pages where pypdf found no selectable text."""
    return ocr_enabled and not has_text


def vision_mode(
    text_source: str, has_images: bool, vision_enabled: bool, scope: str
) -> Optional[VisionMode]:
    """Return how the vision model should see this page, or None to skip it.

    text_source is "text" (pypdf), "ocr" (OCR output) or "none" (nothing yet).

    Economy rules:
    - Pages with no text at all are always transcribed: it is the only way to read them.
    - scope "figures" (default): only pages with selectable text AND embedded images.
      Scanned pages (text came from OCR) are skipped, because the whole page is an
      image and there is no separate figure to describe.
    - scope "all": every page with text gets a figure check, scanned pages included.
      This costs one call per page, so it is meant for documents full of charts.
    """
    if not vision_enabled:
        return None
    if text_source == "none":
        return "transcribe"
    if scope == "all":
        return "figures"
    if text_source == "text" and has_images:
        return "figures"
    return None


def compose_page_text(base: str, figures: str) -> str:
    """Join the page text with the description of its figures, keeping the page together."""
    base = base.strip()
    figures = figures.strip()
    if base and figures:
        return f"{base}\n\n[Figures and charts on this page]\n{figures}"
    return base or figures
