# Running Scholia

## Requirements

- Python 3.11 or newer
- A chat provider with an OpenAI-compatible API, cloud or local
- An embedding provider with an OpenAI-compatible API, which can be a different server
- Python 3.11 or newer (tested on 3.13). The OCR engine (RapidOCR with ONNX Runtime) is installed from `requirements.txt`

## Installation

```bash
cd scholia
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then edit it, following one of the scenarios below

uvicorn app.main:app --reload
```

Open http://localhost:8000. The Swagger documentation is at http://localhost:8000/docs.

If a required variable is missing or invalid, the app does not start. It prints every problem in one message, for example:

```
Invalid configuration. Fix the .env file:
- LLM_MODEL is not configured. Set the model in the .env file.
- VISION_ENABLED=true requires VISION_BASE_URL, VISION_MODEL. To disable vision, use VISION_ENABLED=false.
```

## Choosing a scenario

Only the `.env` changes between scenarios. The code stays the same.

### Scenario 1: everything local, no internet (Ollama)

Install [Ollama](https://ollama.com), then pull the models:

```bash
ollama pull qwen3-embedding:8b     # embeddings (4096 dimensions)
ollama pull qwen3:8b               # chat (or any chat model you prefer)
```

```env
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen3:8b

EMBEDDING_BASE_URL=http://localhost:11434/v1
EMBEDDING_API_KEY=ollama
EMBEDDING_MODEL=qwen3-embedding:8b
EMBEDDING_PROFILE=qwen3
EMBEDDING_TASK=Given a question about study material, retrieve the passages that answer the question
```

The API key can be any text. Local servers do not check it.

### Scenario 2: everything on OpenRouter

Create a key at https://openrouter.ai/keys. Models marked `:free` work for testing at no cost. Check that the model supports tools, because the fallback mode is slower. Model names change often, so confirm the slugs at https://openrouter.ai/models before you copy them.

```env
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=sk-or-v1-...
LLM_MODEL=nvidia/nemotron-3.5-lightning:free

EMBEDDING_BASE_URL=https://openrouter.ai/api/v1
EMBEDDING_API_KEY=sk-or-v1-...
EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-8b:free
EMBEDDING_PROFILE=e5
```

Nemotron Embed uses the `e5` profile. See [EMBEDDINGS.md](EMBEDDINGS.md).

### Scenario 3: chat on OpenRouter, embeddings local (Ollama)

```env
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=sk-or-v1-...
LLM_MODEL=nvidia/nemotron-3.5-lightning:free

EMBEDDING_BASE_URL=http://localhost:11434/v1
EMBEDDING_API_KEY=ollama
EMBEDDING_MODEL=qwen3-embedding:8b
EMBEDDING_PROFILE=qwen3
```

### Scenario 4: chat local (Ollama), embeddings on OpenRouter

```env
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen3:8b

EMBEDDING_BASE_URL=https://openrouter.ai/api/v1
EMBEDDING_API_KEY=sk-or-v1-...
EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-8b:free
EMBEDDING_PROFILE=e5
```

### Scenario 5: LM Studio

Start the server from the Developer tab (default port 1234), then load one chat model and one embedding model.

```env
LLM_BASE_URL=http://localhost:1234/v1
LLM_API_KEY=lm-studio
LLM_MODEL=name-of-the-model-in-the-interface

EMBEDDING_BASE_URL=http://localhost:1234/v1
EMBEDDING_API_KEY=lm-studio
EMBEDDING_MODEL=text-embedding-nomic-embed-text-v1.5
EMBEDDING_PROFILE=none
```

### Scenario 6: vLLM for embeddings

```bash
vllm serve Qwen/Qwen3-Embedding-8B --port 8001
```

```env
EMBEDDING_BASE_URL=http://localhost:8001/v1
EMBEDDING_API_KEY=vllm
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B
EMBEDDING_PROFILE=qwen3
```

## OCR and the vision model

OCR is on by default. It runs locally and only reads pages that have no selectable text.

```env
OCR_ENABLED=true
OCR_DPI=200
```

The vision model is off by default. Turn it on only if you need charts, diagrams, or tables described, or if you have scanned pages that OCR cannot read. It needs a multimodal model that accepts image input.

```env
VISION_ENABLED=true
VISION_BASE_URL=https://openrouter.ai/api/v1
VISION_API_KEY=sk-or-v1-...
VISION_MODEL=a-multimodal-model-that-accepts-images
VISION_SCOPE=figures
VISION_DPI=150
VISION_MAX_PAGES=40
```

[OCR_AND_VISION.md](OCR_AND_VISION.md) explains each option and how it affects cost.

## Checking the system with curl

Upload a PDF:

```bash
curl -X POST http://localhost:8000/documents \
  -F "files=@apostila_fotovoltaica.pdf;type=application/pdf"
```

Follow the processing status (`processando` to `pronto`):

```bash
curl -s http://localhost:8000/documents | python -m json.tool
```

Check the extraction report of one document, including OCR and vision results per page:

```bash
curl -s http://localhost:8000/documents/{id} | python -m json.tool
```

Create a conversation. This step is optional: without a `session_id`, `/chat` creates one that uses every document. Pass `document_ids` to limit which documents the model may search, or `null` for all of them:

```bash
curl -X POST http://localhost:8000/sessions \
  -H "Content-Type: application/json" \
  -d '{"document_ids": null}'
```

Ask a question inside it. Use `-N` so the events show up as they arrive:

```bash
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Qual é a eficiência recorde citada na apostila?", "session_id": "<session id>"}'
```

Expected output: a `session` event, `token` events, `sources`, a second `session` event with the title once the exchange is saved, and `done`.

```
event: session
data: {"session_id": "8c1f6a2e-...", "title": null}

event: token
data: {"text": "A eficiência recorde é de 47,1 por cento "}

event: token
data: {"text": "[apostila_fotovoltaica.pdf, p. 2]."}

event: sources
data: {"sources": [{"document_id": "...", "file": "apostila_fotovoltaica.pdf", "page": 2, "text": "...", "score": 0.4494}]}

event: session
data: {"session_id": "8c1f6a2e-...", "title": "Qual é a eficiência recorde citada na apostila?"}

event: done
data: {}
```

Ask a follow-up in the same conversation. The server keeps the history and sends the last 10 messages to the model, so the request only carries the question and the `session_id`:

```bash
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "e sobre o biodiesel?", "session_id": "<session id>"}'
```

The question and the answer are saved only when the answer finishes without errors. If the provider fails, nothing is saved, and you can send the same question again.

Manage conversations:

```bash
curl -s http://localhost:8000/sessions | python -m json.tool        # saved conversations
curl -s http://localhost:8000/sessions/{id} | python -m json.tool   # messages and sources

# change which documents the model may search (null means all of them)
curl -X PATCH http://localhost:8000/sessions/{id} \
  -H "Content-Type: application/json" -d '{"document_ids": ["<document id>"]}'

curl -X PATCH http://localhost:8000/sessions/{id} \
  -H "Content-Type: application/json" -d '{"title": "Prova de álgebra"}'

curl -X DELETE http://localhost:8000/sessions/{id}
```

A conversation with no saved message is not listed, and empty ones older than a day are removed at startup.

After changing the embedding model, reindex:

```bash
# change EMBEDDING_MODEL in .env and restart the server, then:
curl -X POST http://localhost:8000/documents/reindex \
  -H "Content-Type: application/json" -d '{"todos": false}'
```

Other useful endpoints:

```bash
curl -s http://localhost:8000/health | python -m json.tool
curl -X DELETE http://localhost:8000/documents/{id}
```

## Running the tests

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```

No test calls a remote model. The OCR tests use the local RapidOCR engine. If it is not installed, those tests are skipped.

## Troubleshooting

- **"Vision model not found (check VISION_MODEL)".** Check `VISION_MODEL` for a typo. Model names are case-sensitive.
- **"The model rejected the image".** The model does not accept image input. Pick a multimodal model.
- **Documents show `desatualizado`.** The embedding model or profile changed. Run `POST /documents/reindex`.
- **"This PDF has no extractable text, even with OCR".** The pages may be too blurred for OCR. Try `OCR_DPI=300`, or enable the vision model.
- **"No documents are selected in this conversation" (HTTP 409, `empty_scope`).** The conversation is limited to documents that were deleted or deselected. Tick at least one document in the left panel, or send `{"document_ids": null}` in a `PATCH` to use all of them.
- **The first OCR run is slow.** The models load on the first page that needs OCR. Later pages are faster.
