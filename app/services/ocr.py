"""Local OCR with RapidOCR (ONNX models, no external API and no system binary).

The engine is loaded lazily, on the first page that needs it, so applications
without scanned PDFs never pay the import or memory cost.
"""

from __future__ import annotations

import io
import logging
import threading

log = logging.getLogger("scholia.ocr")


class OcrError(Exception):
    """OCR unavailable or failed for a page."""


class OcrEngine:
    def __init__(self) -> None:
        self._engine = None
        self._lock = threading.Lock()  # RapidOCR is not documented as thread-safe

    def _load(self):
        if self._engine is None:
            try:
                from rapidocr import RapidOCR
            except ImportError as exc:
                raise OcrError(
                    "RapidOCR não instalado. Rode: pip install rapidocr onnxruntime"
                ) from exc
            log.info("Carregando modelo de OCR (primeira página sem texto)...")
            self._engine = RapidOCR()
        return self._engine

    def recognize(self, png: bytes) -> str:
        """Return the recognized lines of a PNG page, joined by newlines."""
        with self._lock:
            engine = self._load()
            try:
                output = engine(_png_to_bgr_array(png))
            except Exception as exc:
                raise OcrError(f"falha no OCR ({type(exc).__name__})") from exc
        # RapidOCR 3.x: .txts is a tuple of recognized lines, or None when nothing is found
        lines = output.txts or ()
        return "\n".join(line for line in lines if line.strip())


def _png_to_bgr_array(png: bytes):
    import numpy as np
    from PIL import Image

    image = Image.open(io.BytesIO(png)).convert("RGB")
    return np.array(image)[:, :, ::-1]  # RapidOCR follows the OpenCV convention (BGR)
