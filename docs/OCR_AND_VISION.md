# OCR and the vision model

Many course PDFs are scans or slides with figures, and not plain text. Scholia reads them in three layers. Each layer runs only when it is needed.

## What each layer does

1. **Selectable text (pypdf).** Pages with a text layer are read directly. This is free and fast.
2. **OCR (RapidOCR).** Pages without any text are rendered to an image and recognized locally. This needs no API and no external binary. It is on by default.
3. **Vision model (optional).** A multimodal model reads the page image. It either describes figures, charts, diagrams, and tables, or transcribes a page that has no readable text. It is off by default because each page costs a request.

The PDF file itself is never sent to a provider. Page images go to the vision model only when it is enabled. Extracted text goes to the embedding provider and the chat model, so use a local embedding server if the material must stay on your machine.

## Decision rules

These rules live in `app/services/page_plan.py`, and their tests are in `tests/test_page_plan.py`.

| Page situation | OCR | Vision, `VISION_SCOPE=figures` | Vision, `VISION_SCOPE=all` |
|---|---|---|---|
| Selectable text, no images | no | no | describe figures (usually "nothing relevant") |
| Selectable text with images (figures) | no | describe figures | describe figures |
| Scanned page (no text) | yes | no, the whole page is an image | describe figures |
| Scanned page where OCR also fails | yes, no result | transcribe the page | transcribe the page |

Two rules deserve attention:

- A page with no text at all is always transcribed when the vision model is on. That is the only way to read it.
- With `figures` scope, a scanned page is not described for figures. A scanned page is a single image, so there is no separate figure to describe. If your scanned material has many charts, use `all`.

## Settings

```env
OCR_ENABLED=true
OCR_DPI=200

VISION_ENABLED=false
VISION_BASE_URL=https://openrouter.ai/api/v1
VISION_API_KEY=
VISION_MODEL=
VISION_SCOPE=figures
VISION_DPI=150
VISION_MAX_PAGES=0
```

| Setting | Effect |
|---|---|
| `OCR_ENABLED` | Turns OCR on or off. With `false`, pages without text stay without text. |
| `OCR_DPI` | Resolution used to render pages for OCR. Higher values read small print better and take longer. Allowed range: 72 to 300. |
| `VISION_ENABLED` | Turns the vision model on. When it is on, `VISION_BASE_URL`, `VISION_API_KEY`, and `VISION_MODEL` are required. |
| `VISION_SCOPE` | `figures` describes only pages with text and images. `all` checks every page. |
| `VISION_DPI` | Resolution of the image sent to the model. Lower values cost fewer tokens. 150 is a reasonable default for slides and textbooks. |
| `VISION_MAX_PAGES` | Maximum number of vision calls per document. Zero means no limit. Calls that fail still count, because they are paid attempts too. |

## Saving money

- Keep `VISION_ENABLED=false` unless you need figures or unreadable scans. OCR alone costs nothing.
- Use `VISION_SCOPE=figures`. It skips the scanned pages that have no separate figures.
- Set `VISION_MAX_PAGES` to a value that fits your budget. For a 200-page book, a limit of 40 covers the first chapters at a predictable cost.
- Lower `VISION_DPI` if the figures are simple, such as a bar chart or a diagram with large labels.
- Remember that the vision model runs once per document during upload. Searches afterwards use stored text, so the cost is not repeated for each question.

## Failure behavior

Failures stay local to the page that caused them.

- If OCR fails on a page, that page is left without text. Other pages continue.
- If the vision model fails, the page keeps its text, and the failure is counted.
- After three failures in a row, the vision model is not called again for that document. The remaining pages are processed without it. This avoids paying for a provider that is down or that rejects images.
- If no page ends up with text, the document is marked `erro`.

Every outcome is stored in the extraction report, so the interface can warn the user.

## The extraction report

`GET /documents/{id}` includes an `extraction` object:

```json
{
  "pages": 12,
  "from_text": 7,
  "from_ocr": 4,
  "from_vision": 0,
  "figures_described": 2,
  "vision_calls": 2,
  "ocr_errors": 0,
  "vision_errors": 0,
  "without_text": [9],
  "warnings": []
}
```

The document list shows the report as short notes. Pages in `without_text` are not searchable. The notes list them, so the user can check the original file or enable a fallback.

## Known limitations

- **OCR can drop accents.** In testing, "Eficiência" came out as "Eficiencia". Search still works in most cases, but the vision model reads accented text more reliably.
- **OCR works best on printed text.** Handwriting, very small type, or low-resolution scans may be read badly. Raise `OCR_DPI` or use the vision model.
- **The vision model must accept images.** If it does not, its requests fail with a message saying the model refused the image.
- **Figures inside scanned pages are skipped with `figures` scope.** This is deliberate, to save cost. Use `all` if you need them.
- **Descriptions are model output.** A chart described by a model can be misread. Treat the description as a helper and check the original page when accuracy matters.
- **Vision results are not cached across uploads.** Deleting and uploading the same file pays again.
