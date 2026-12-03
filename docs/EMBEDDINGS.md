# Embeddings

Scholia does not embed text as-is. Model families expect different formats for queries and for documents, and that difference often decides whether a search works well. The `EMBEDDING_PROFILE` setting selects the format.

## The three profiles

| Profile | Query (`format_query`) | Document (`format_document`) | Models |
|---|---|---|---|
| `qwen3` | `Instruct: {EMBEDDING_TASK}\nQuery:{text}` | plain text | Qwen3-Embedding (0.6B, 4B, 8B) |
| `e5` | `query: {text}` | `passage: {text}` | E5 family; NVIDIA Nemotron Embed |
| `none` | plain text | plain text | OpenAI text-embedding-3 and similar |

Details that matter:

- In the `qwen3` profile, there is no space after `Query:`. The official format is `Instruct: {task}\nQuery:{query}`, as shown on the Qwen3-Embedding model card. The default `EMBEDDING_TASK` in `.env.example` fits study material.
- Document chunks are embedded with `format_document`. Questions are embedded with `format_query`. The two are never swapped.
- Changing the profile changes the signature of the stored vectors. Documents become `desatualizado` until you reindex.

## Qwen3-Embedding locally (Ollama)

This is the default in `.env.example`.

```bash
ollama pull qwen3-embedding:8b
```

```env
EMBEDDING_BASE_URL=http://localhost:11434/v1
EMBEDDING_API_KEY=ollama
EMBEDDING_MODEL=qwen3-embedding:8b
EMBEDDING_PROFILE=qwen3
EMBEDDING_TASK=Given a question about study material, retrieve the passages that answer the question
```

The 8B model produces 4096-dimensional vectors and has a 32K context window. Scholia still uses chunks of 800 characters, because smaller chunks retrieve more precisely. The model supports Matryoshka reduction, which is covered below.

If the machine has no GPU, use `qwen3-embedding:0.6b` instead. The rest of the configuration stays the same. Quality drops, but search runs on a CPU.

## NVIDIA Nemotron Embed on OpenRouter (free)

These notes come from testing done in November 2026, against the model card and the OpenRouter endpoint. Confirm the model slug at https://openrouter.ai/models before you use it, because free tiers change.

- The model uses the same asymmetric format as E5. The model card asks for the `query:` prefix on queries and the `passage:` prefix on documents. The endpoint is OpenAI-compatible and does not add these prefixes, so Scholia adds them through the `e5` profile.
- The 8B version produces 4096 dimensions. The 1B version produces 2048. Vectors are L2-normalized.
- The model supports Matryoshka truncation. OpenRouter accepts the `dimensions` parameter (tested at 1024).
- The model is multimodal (text and page images). Scholia sends only text, so no code change is needed.

Recommended configuration:

```env
EMBEDDING_BASE_URL=https://openrouter.ai/api/v1
EMBEDDING_API_KEY=sk-or-v1-...
EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-8b:free
EMBEDDING_PROFILE=e5
```

The `e5` profile already covers this model, so the only change from the Qwen3 setup is `EMBEDDING_PROFILE=e5`. `EMBEDDING_TASK` is not used by this profile, and leaving it filled in is harmless.

### E5 on local servers

If you serve an E5 model yourself, for example `intfloat/multilingual-e5-large` through vLLM or LM Studio, use the `e5` profile. The prefixes are the same.

## Choosing a profile

- Qwen3-Embedding (Ollama, vLLM, OpenRouter): `qwen3`
- Nemotron Embed, NV-EmbedQA, E5: `e5`. BGE-M3 may work with `none`, but test it.
- OpenAI text-embedding-3, Mistral Embed, Nomic through LM Studio: `none`
- When unsure, start with `none`. If retrieval is weak, switch to the profile of the model's family and reindex with `POST /documents/reindex`.

## EMBEDDING_DIMENSIONS (Matryoshka)

Models trained with Matryoshka loss can truncate their vectors to a smaller size with a small loss in quality. That reduces storage. Set the value only if the server accepts it:

```env
EMBEDDING_DIMENSIONS=1024
```

Scholia sends the parameter only when the value is set. If the server rejects it with a 400 error, Scholia logs the error and keeps going without the parameter for the rest of the process. The real dimension returned by the server is always stored with each chunk. If it differs from the query vector later, for example after a model change, the document is marked `desatualizado` and left out of search until it is reindexed.

## Checking a provider quickly

```bash
curl -s -X POST http://localhost:11434/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3-embedding:8b", "input": ["query: teste"]}' \
  | python3 -c "import json,sys; d=json.load(sys.stdin); print('dims:', len(d['data'][0]['embedding']))"
```

The output shows the vector size, which you can compare with the value you expect.
