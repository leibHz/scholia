# Design decisions

This file records why the main choices were made, so that a future change knows what it would break.

## Architecture

**One OpenAI-compatible client for everything, with a configurable `base_url`.**
OpenRouter, Ollama, LM Studio, vLLM, Groq, and OpenAI all speak the same API. One client covers them. The chat and embedding profiles are independent, so cloud and local models can be mixed. Switching scenarios only changes the `.env`.

**`AsyncOpenAI` with a 60-second timeout and 2 retries.**
Chat needs asynchronous streaming so the server keeps serving other requests during an answer. The client's built-in retries absorb short network failures.

**SQLite and numpy, with no vector database and no sentence-transformers.**
The target user runs the app on a personal computer. SQLite and numpy need no extra service. A search is a dot product over a matrix loaded from the database. For study-sized collections (thousands of chunks) it is instant, and it avoids heavy dependencies such as PyTorch.

**Normalized vectors at ingestion, dot product at search time.**
Cosine similarity equals the dot product when vectors have unit length. Normalizing once at storage and once at query time avoids dividing by norms on every search, and keeps scores in [-1, 1].

**float32 stored with `numpy.asarray(..., dtype=np.float32).tobytes()`.**
Half the size of float64, with enough precision for similarity search.

**Chunks of 800 characters with 120 overlap, never crossing a page.**
A citation has to be exactly `[file.pdf, p. X]`. A chunk that spanned two pages would make the citation ambiguous. The Qwen3 context window is 32K, but large chunks retrieve worse for study questions, so the window size is not a reason to use bigger chunks.

## Embeddings

**A separate profile module (`embedding_profiles.py`).**
Model families expect different formats. Qwen3 uses `Instruct: ...\nQuery:...` for queries, while E5 and Nemotron use `query:` and `passage:`. The difference between formatting a query and formatting a document is the most important part of retrieval, so it is isolated, tested, and hard to break by accident.

**`EMBEDDING_DIMENSIONS` is sent only when set, and a rejection degrades gracefully.**
Only models with Matryoshka training accept the parameter. If a server rejects it, the client logs the error, stops sending it, and continues.

**Each chunk stores its model, profile, and real vector size.**
The real size is what catches mismatches after the server has answered, because the configured dimension is not always the one returned. Comparing the stored signature at startup and at query time marks mismatched documents as `desatualizado` and keeps them out of search. Mixing vectors from different models gives meaningless results without any error, so the status makes the problem visible.

## Ingestion and storage

**Heavy work runs in threads (`asyncio.to_thread`).**
pypdf, page rendering, OCR, and database calls block. Running them on the event loop would freeze every other request. Each database operation opens its own connection with `PRAGMA foreign_keys = ON` and a busy timeout.

**Upload returns 201 before processing starts (`BackgroundTasks`).**
The interface shows "processando" and refreshes the list every few seconds. The user does not wait on a request that can take minutes.

**The final write is one transaction.**
Deleting old chunks, inserting new ones, and setting the status to `pronto` happen in one commit. A failure midway (a provider goes down, a PDF breaks) leaves the document in `erro` with no partial chunks. The initial delete makes the function idempotent, and reindexing reuses that.

**WAL mode and a write lock in the service.**
WAL lets reads continue during writes. An `asyncio.Lock` serializes writes from simultaneous uploads and reindexing.

**`ON DELETE CASCADE` for chunks.**
Deleting a document removes its chunks in one operation, so no orphaned rows remain.

**Schema changes use an explicit migration.**
`CREATE TABLE IF NOT EXISTS` does not add columns to an existing table. `_migrate` in `db/connection.py` adds `extraction_report` when it is missing, so existing databases keep their data.

## OCR and vision

**RapidOCR for OCR.**
It installs with `pip`, runs on ONNX models on the CPU, and needs no system binary. Tesseract would need a separate installation on Windows, and the setup cost lands on the user. RapidOCR reads printed Portuguese well, with a known weakness on some accents (see [OCR_AND_VISION.md](OCR_AND_VISION.md)).

**RapidOCR 3.x (`rapidocr`) instead of `rapidocr_onnxruntime`.**
The older `rapidocr_onnxruntime` package stops at Python 3.12, so `pip install -r requirements.txt` failed on Python 3.13. The `rapidocr` 3.x package has no upper Python limit, bundles its models, and uses ONNX Runtime, which is installed as a separate requirement. The requirements were tested on a clean Python 3.13 environment with both `pip` and `uv`.

**pypdfium2 for rendering.**
It ships as a wheel and renders pages without Poppler. The same Windows-friendly argument applies.

**The vision model is optional and off by default.**
Every page sent to a multimodal model costs tokens. Most users want their text searchable and do not need figure descriptions, so the default should cost nothing.

**Economy rules are pure functions.**
`page_plan.py` decides, page by page, whether OCR or vision runs. It has no I/O, so the rules are tested directly and the cost behavior is easy to reason about.

**A circuit breaker for the vision model.**
Three failures in a row stop the calls for that document. Without it, a provider that is down would cost a timeout for every page.

**Failures are per page, not per document.**
A failed OCR or vision call leaves that page without a new text. The document still becomes `pronto` if other pages have text. Only a document with no text at all becomes `erro`. A silent loss would be worse than a visible warning, so every failure is recorded in the report.

**The extraction report is stored as JSON in SQLite.**
It is written with the chunks, so the report always matches what was indexed. The API parses it into a typed schema.

## Chat

**The model decides when to search (tool calling).**
General questions such as "oi" or "summarize our conversation" trigger no embedding calls. The tool `buscar_no_documento(consulta, documento_id?)` returns the file, page, passage, and score, and the model cites from those.

**At most 3 tool rounds.**
After 3 searches, the next request has no tools, which forces a final answer. This prevents loops with models that keep calling the tool.

**Automatic fallback without tools.**
Some models do not support tools. Those models return a 400 error that mentions tools. The agent records that in the runtime configuration and stops trying on every question. It then searches with the user's question and puts the passages in the system prompt, using the same citation format. The user sees the same kind of answer. The mode appears in the log and in `/health`.

**Conversations are saved on the server.**
The first version kept no state and let the client send the history, so every conversation disappeared when the page changed. Now a session owns its messages, and `/chat` takes the question and a `session_id`. The model still receives only the last 10 messages, so a long conversation does not grow the cost of each question. The client no longer decides what the model sees as history.

**A question and its answer are saved together, and only after a good answer.**
If the question were saved first and the provider then failed (a rate limit on a free model is common), the history would hold a question with no answer, and the next request would send two user messages in a row. Saving both in one transaction after the answer ends cleanly avoids that. The cost is that a failed question is not in the saved conversation. The interface puts it back in the input so it can be sent again.

**The document scope is a join table, not a JSON list.**
`session_documents` has foreign keys with `ON DELETE CASCADE`, so deleting a document removes it from every scope without extra code. A flag, `all_documents`, tells "every document, including future ones" apart from "this exact list". Without the flag, a scope emptied by deletions could not be told apart from "all", and a conversation would silently start searching documents the user had deselected.

**The scope is enforced in the retriever, and the model cannot widen it.**
Putting the restriction in the prompt would only ask the model to behave. The retriever takes the scope as a parameter, and a `documento_id` requested by the model is intersected with it. The fallback mode uses the same path.

**An empty scope is an error, not "all documents".**
`/chat` answers HTTP 409 and the interface blocks the send with a message. Searching everything when the user selected nothing would be the opposite of what they asked for.

**The page does not reopen the last conversation by itself.**
A reload starts a new conversation, and the "Conversations" dialog lists the saved ones. Reopening automatically was left out on purpose: it is easy to add, and the first version should do exactly what was asked.

**Streaming over SSE with `session`, `token`, `sources`, `error`, and `done` events.**
The browser's `EventSource` cannot send POST requests, so the interface reads the stream with `fetch` and a `ReadableStream`. If the client disconnects, the generator is cancelled and the model stream is closed in a `finally` block.

**A strict system prompt.**
Free models were seen answering "capital of Australia" from memory. The prompt forbids using outside knowledge, even for trivial questions. When the answer is missing, it requires the model to say so in the language of the user's most recent message rather than prescribing a fixed Portuguese sentence. It also asks for plain text because the interface does not render Markdown.

**The full chat agent loop has no automated end-to-end tests right now.**
The tests used a fake LLM to script tool calls and streams. That fake was removed on purpose, because the project should not depend on fake model behavior. The AI language and tool contracts have focused tests, but the complete agent loop and the saving of an exchange in `/chat` are covered only by manual checks, using the `curl` examples in [RUNNING.md](RUNNING.md). Everything around them is tested: the session service, the document scope in the retriever, and the routes that fail before any model call (unknown session, empty scope). Recreating the end-to-end coverage with a real local model in a separate script is a reasonable next step.

## Frontend

**Plain HTML, CSS, and JavaScript served by FastAPI.**
There is no build step, no `node_modules`, and no framework. A student can clone the repository, install the requirements, and run it. Colors are CSS variables on `:root`. The palette is black and gray, with red used only for the primary button, active states, and errors. There are no gradients, shadows, or decorative icons.

**Notes from the extraction report are rendered with `textContent`.**
Text extracted from a PDF is untrusted, so it never goes into `innerHTML`.

## Tests

**Deterministic fake embeddings.**
The fake maps words to dimensions with CRC32, so similar texts produce similar vectors, and it needs no network. It is used for the embedding client only.

**Real PDFs generated in code.**
A small generator writes PDFs with selectable text for each page. Scanned pages are created with Pillow. This tests chunking, extraction, OCR, and the upload endpoints with real files.

**Real OCR in the tests, skipped when unavailable.**
The OCR tests exercise the RapidOCR engine on a generated image. They skip with a clear reason when the package is not installed, so the suite still runs without it.

**Composition through `create_app(settings, embedding_client=...)`.**
No globals and no monkeypatching. The tests build the application with the dependencies they need, the same way the lifespan builds the real one.
