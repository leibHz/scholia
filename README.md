# Scholia

Scholia is a study assistant for your own material. You upload PDFs such as textbooks, slides, and lecture notes, then ask questions in your preferred language. Answers follow the language of your most recent message and come only from those files. Each claim cites the file and page it came from, like `[textbook.pdf, p. 12]`. If the answer is not in the documents, Scholia says so instead of guessing.

It works with any OpenAI-compatible provider, selected by base URL. You can run everything locally with no internet access, or mix a cloud chat model with local embeddings.

Portuguese version: [README.pt-BR.md](README.pt-BR.md)

## Features

- Upload of one or more PDFs, processed in the background
- Text extraction page by page
- OCR for scanned pages, running locally and at no cost
- Optional vision model for charts, diagrams, and tables, off by default
- Chunks never cross page boundaries, so citations point to one exact page
- Streamed answers with citations and expandable sources
- Chat sessions saved in the database, with a dialog to continue earlier conversations
- A per-conversation choice of which documents the model may search, enforced on the server
- Re-indexing when the embedding model changes
- A per-document report that says which pages came from text, OCR, or the vision model, and which pages had no readable text

## How it works

1. PDFs are checked for extension, MIME type, size, and header, then stored under a UUID name. Processing runs in the background.
2. pypdf reads each page. Pages without selectable text go through OCR. If you enable the vision model, it describes figures or transcribes pages that OCR cannot read. See [docs/OCR_AND_VISION.md](docs/OCR_AND_VISION.md).
3. Each page is split into chunks of 800 characters with 120 characters of overlap. The chunks are embedded in batches and stored in SQLite as normalized float32 vectors.
4. The chat model decides when to search the documents, using tool calling, and it only searches the documents selected for the conversation. Models without tool support fall back to a mode that searches before answering.
5. The answer streams over Server-Sent Events, with citations and a list of sources. The question and the answer are saved in the conversation once the answer finishes without errors.
6. Changing the embedding model marks the affected documents as outdated. They stay out of search until you run `POST /documents/reindex`.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # edit it; see docs/RUNNING.md
uvicorn app.main:app --reload
```

Open http://localhost:8000. The Swagger documentation is at http://localhost:8000/docs.

If the configuration is incomplete or invalid, the app stops at startup and lists every problem it found.

## Main settings

| Variable | Default | What it controls |
|---|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | required | Chat model |
| `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL` | required | Embedding model |
| `EMBEDDING_PROFILE` | `none` | Query and document format: `qwen3`, `e5`, or `none` |
| `OCR_ENABLED` | `true` | OCR for pages without selectable text |
| `VISION_ENABLED` | `false` | Optional multimodal model |
| `VISION_SCOPE` | `figures` | `figures` describes only pages with images; `all` checks every page |
| `VISION_MAX_PAGES` | `0` | Cap on vision calls per document (0 means no cap) |

The complete list is in `.env.example`, and each option is explained in [docs/RUNNING.md](docs/RUNNING.md).

## Tests

```bash
python -m pytest tests/ -v
```

The suite has 126 tests and none of them calls a remote model. Embeddings in the tests come from a deterministic fake. The OCR tests run the real local RapidOCR engine and are skipped automatically if it is not installed. Sessions, the document scope, session routes, and AI language/tool contracts are tested. The full chat agent loop itself has no automated end-to-end tests at the moment. Check it with the `curl` examples in [docs/RUNNING.md](docs/RUNNING.md). The reason is explained in [docs/DECISIONS.md](docs/DECISIONS.md).

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): diagrams, the ingestion and chat pipelines, and the code layers
- [docs/RUNNING.md](docs/RUNNING.md): setup scenarios for Ollama, LM Studio, vLLM, and OpenRouter, plus `curl` examples
- [docs/EMBEDDINGS.md](docs/EMBEDDINGS.md): the `qwen3`, `e5`, and `none` profiles, and how to choose one
- [docs/OCR_AND_VISION.md](docs/OCR_AND_VISION.md): how scanned pages and figures are read, and how to keep costs down
- [docs/DECISIONS.md](docs/DECISIONS.md): why each main choice was made

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Main interface |
| GET | `/health` | Application status and provider configuration |
| POST | `/documents` | Upload PDFs (multipart) |
| GET | `/documents` | List documents with status, pages, and chunks |
| GET | `/documents/{id}` | Document details, including the extraction report |
| DELETE | `/documents/{id}` | Delete the document, its chunks, and its file |
| POST | `/documents/reindex` | Regenerate vectors (outdated documents by default) |
| POST | `/chat` | Question plus `session_id`; the answer streams as SSE events (`session`, `token`, `sources`, `error`, `done`) |
| GET | `/sessions` | Saved conversations, most recent first |
| POST | `/sessions` | Create a conversation, optionally with the documents it may search |
| GET | `/sessions/{id}` | Open a conversation with its messages and sources |
| PATCH | `/sessions/{id}` | Rename it or change the documents it may search |
| DELETE | `/sessions/{id}` | Delete the conversation and its messages |

## Project layout

```
app/                    FastAPI application
  api/                  routes
  schemas/              Pydantic request and response models
  services/             ingestion, OCR, vision, retrieval, chat agent, provider clients
  db/                   connection handling, SQL repositories, schema
  config.py             settings loaded from the environment
static/ templates/      plain HTML, CSS, and JavaScript interface
tests/                  unit, integration, and endpoint tests
docs/                   documentation
data/                   created at runtime (SQLite database and uploads); not versioned
.env.example            configuration template
```
