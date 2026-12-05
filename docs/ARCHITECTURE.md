# Architecture

Scholia is a retrieval-augmented generation (RAG) application that runs locally. A user uploads PDFs and asks questions. The system answers in the language of the user's most recent message, using only the document text and citing the file and page of each claim.

## Overview

```mermaid
flowchart TB
    subgraph Client
        UI["Interface (HTML, CSS, JavaScript)<br/>upload, list, streaming chat"]
    end

    subgraph FastAPI["FastAPI backend"]
        ROUTES["api/ (routes and Pydantic schemas)"]
        AGENT["services/agent.py<br/>tool calling loop and fallback"]
        ING["services/ingestion.py<br/>upload, extraction, chunking, storage"]
        EXTRACT["services/page_extraction.py<br/>text, OCR, vision per page"]
        RETR["services/retriever.py<br/>cosine similarity with numpy"]
        SESS["services/sessions.py<br/>conversations, history, document scope"]
        DEP["dependencies.py (Depends)"]
    end

    subgraph Providers["OpenAI-compatible providers (configurable base_url)"]
        CHAT["Chat profile<br/>AsyncOpenAI, streaming"]
        EMB["Embedding profile<br/>AsyncOpenAI, batches"]
        VIS["Vision profile (optional)<br/>multimodal chat"]
    end

    subgraph Local["Local services"]
        OCR["RapidOCR (ONNX, on the CPU)"]
        RENDER["pypdfium2 (page rendering)"]
    end

    subgraph Storage["Local storage"]
        SQLITE[("SQLite<br/>documents and chunks (float32 BLOB)")]
        FILES[("UPLOAD_DIR<br/>PDFs with UUID names")]
    end

    UI -->|multipart/form-data| ROUTES
    UI -->|POST /chat (SSE)| ROUTES
    ROUTES --> DEP --> AGENT
    ROUTES --> DEP --> ING
    ROUTES --> DEP --> SESS
    SESS -->|history and document scope| SQLITE
    ING --> EXTRACT
    EXTRACT --> OCR
    EXTRACT --> RENDER
    EXTRACT --> VIS
    AGENT -->|"buscar_no_documento(consulta)"| RETR
    RETR --> EMB
    ING --> EMB
    ING -->|"single transaction"| SQLITE
    RETR --> SQLITE
    AGENT -->|stream| CHAT
    ING --> FILES
```

## Ingestion pipeline (POST /documents)

```mermaid
sequenceDiagram
    participant U as Interface
    participant API as POST /documents
    participant Bg as Background task
    participant P as pypdf
    participant X as Page extraction
    participant E as Embeddings (batches)
    participant DB as SQLite

    U->>API: multipart with 1 to N PDFs
    API->>API: validate extension, MIME type, size, %PDF header
    API->>DB: record with status "processando"
    API-->>U: 201 with the created documents
    API->>Bg: process_document(id)
    Bg->>P: extract_pages (in a thread)
    Bg->>X: extract text, OCR, and vision per page
    X-->>Bg: one text per page and an extraction report
    Bg->>Bg: chunk each page (800/120, never crossing pages)
    Bg->>E: embed_documents (format_document, batches of 32)
    E-->>Bg: normalized float32 vectors
    Bg->>DB: delete old chunks, insert new ones, set "pronto" (one transaction)
    Note over Bg,DB: failure midway sets "erro" and leaves no partial chunks
```

Page extraction has its own pipeline. See [OCR_AND_VISION.md](OCR_AND_VISION.md) for the decision rules.

### Stages and progress

Each document records the stage it is in, so the interface can show what is happening. The fields are `stage`, `progress_current`, `progress_total`, and `indexed_at`, and they come from `GET /documents` and `GET /documents/{id}`.

| Stage | Progress | Meaning |
|---|---|---|
| `iniciando` | none | The run has started. |
| `extraindo` | page n of N | pypdf, OCR, and the vision model are reading the pages. |
| `gerando_embeddings` | chunk n of N | Embeddings are being generated, one batch at a time. |
| `gravando` | none | The chunks are being written in one transaction. |
| `pronto` | none | The document is searchable. `indexed_at` holds the time it became available. |

A document is searchable only in `pronto`. While it is `processando`, the chat banner says that questions use only the ready documents. The `stage` is cleared when processing fails, so the status `erro` is never shown next to a stage.

## Chat with tool calling (POST /chat, SSE)

```mermaid
sequenceDiagram
    participant U as Interface
    participant C as POST /chat
    participant A as ChatAgent
    participant M as Chat model
    participant R as Retriever
    participant S as SessionService

    U->>C: {question, session_id}
    C->>S: load the session (document scope) and its last 10 messages
    C-->>U: event: session (id and title)
    C->>A: stream(history, question, document_ids)
    A->>M: request with tools (if supported)
    M-->>A: tool_call: buscar_no_documento(consulta)
    A->>R: search(consulta, document_ids), returns TOP_K passages
    A->>M: tool result (file, page, passage, score)
    M-->>A: answer tokens (streamed)
    A-->>U: event: token (text as it arrives)
    A-->>U: event: sources (sources used)
    C->>S: save question and answer (only if the answer had no error)
    C-->>U: event: session (title)
    C-->>U: event: done
    Note over A,M: No tool support? Search first and inject the passages<br/>into the system prompt. At most 3 tool rounds.
```

## Re-indexing control

Each chunk stores `embedding_model`, `embedding_profile`, and `embedding_dimensions`, which is the real size of the vector. At startup, and again at search time, the current signature is compared with the stored one.

- A mismatch in model, profile, or dimension marks the document `desatualizado` (outdated). Outdated documents are excluded from search and appear in a warning on the main page.
- `POST /documents/reindex` regenerates the vectors. By default it only touches outdated documents. With `{"todos": true}` it also covers ready and failed documents.
- If the configuration goes back to matching the stored vectors, the document returns to `pronto` without being processed again.

Vectors from different models are never mixed in one search.

## Sessions and document scope

A session is a saved conversation. It lives in three tables: `sessions` (title, timestamps, and an `all_documents` flag), `session_documents` (the documents it may search), and `messages` (each message with the sources used in the answer).

- **Scope.** `all_documents = 1` means every document, including the ones uploaded later. Otherwise the model may search only the rows in `session_documents`. The foreign keys cascade, so deleting a document removes it from every scope. If that empties a scope, the scope stays empty. It never turns into "all documents" by accident, and `/chat` answers with HTTP 409 until a document is selected.
- **Enforcement.** The scope is applied inside the retriever, not in the prompt. When the model asks for a specific document with `documento_id`, the request is intersected with the scope and can never widen it. The fallback mode (no tool calling) applies the same scope.
- **History.** The server owns it. `/chat` receives the question and the `session_id`, reads the last 10 messages from the database, and sends them to the model.
- **Saving.** A question and its answer are saved together, in one transaction, after the answer finishes without errors. A failed, empty, or cancelled answer saves nothing, so the history never contains a question without an answer. The title comes from the first question unless one was set.
- **Cleanup.** A conversation with no saved message is hidden from the list. A conversation created by `/chat` itself is deleted if its first answer fails, and empty ones older than a day are removed at startup.

## Layers

| Layer | Responsibility |
|---|---|
| `app/api/` | Receives the request, validates it with Pydantic schemas, calls services |
| `app/services/` | Business rules: ingestion, extraction, OCR, vision, retrieval, agent, sessions, provider clients |
| `app/db/` | `connection.py` handles connections and threads, `repositories.py` holds the SQL |
| `app/schemas/` | Request and response models with examples for Swagger |
| `app/dependencies.py` | Injection with `Depends`, taken from `app.state` |
| `app/__init__.py` | `create_app`: composition, lifespan, error handlers |

## Design rules

- **No globals for model clients.** Composition happens in the lifespan, and routes receive their dependencies through `Depends`. Tests build the app with `create_app(settings, embedding_client=...)`.
- **The event loop is never blocked.** pypdf, rendering, OCR, and database calls run through `asyncio.to_thread`. The embedding and chat clients are asynchronous. Ingestion runs in `BackgroundTasks` after the upload response is sent.
- **One error format.** Every error returns `{"error": {"code": ..., "message": ...}}`. Tracebacks go to the log only.
- **No provider-specific SDKs.** Everything uses the official `openai` client with a configurable `base_url`. OpenRouter, Ollama, LM Studio, vLLM, Groq, and OpenAI run the same code.
- **Optional features stay optional.** OCR and the vision model are separate services with their own settings. When a feature is disabled, its code path is never reached.
