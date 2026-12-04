# English Localization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the frontend and AI-facing text English while making chat answers follow the user's current language.

**Architecture:** Keep the existing FastAPI, vanilla JavaScript, and tool-calling design. Change prompt/schema contracts and presentation text without migrating persisted status values or public routes. Add focused contract tests, then run the existing suite to catch compatibility regressions.

**Tech Stack:** Python, FastAPI, Pydantic, vanilla HTML/JavaScript, pytest.

**Spec:** `docs/superpowers/specs/2026-12-04-english-localization-design.md`

## Global Constraints

- Chat responses must follow the language of the user's most recent message; no fixed Portuguese response rule.
- All AI prompts, tool definitions, tool payloads, Python docstrings, and visible frontend text must be English.
- Preserve routes, error codes, stored status/stage values, and the `todos` reindex field.
- Preserve source language during vision transcription.

## Review Focus

- A user switching languages between messages should receive answers in the latest message's language; Task 1 pins the prompt contract.
- A missing retrieval result should not force an English or Portuguese refusal; Task 1 checks the language-neutral instruction.
- Existing documents with Portuguese status values must still render; Task 3 tests English labels while Task 2 preserves enum values.
- Scanned documents must not be translated during transcription; Task 1 checks the vision prompt contract.
- Tool calls using the old Portuguese argument names must no longer be required; Task 1 tests the new argument and payload names.

---

### Task 1: AI Language and Tool Contracts

**Files:**
- Create: `tests/test_ai_localization.py`
- Modify: `app/services/agent.py`
- Modify: `app/services/vision.py`

**Interfaces:**
- Produces: `TOOL_NAME == "search_documents"`; tool arguments `query` and `document_id`; tool payload keys `results`, `total`, `warning`, and `error`.
- Preserves: `ChatAgent.stream(...)`, `VisionClient.describe(...)`, citation syntax, and source objects.

- [ ] **Step 1: Write failing localization contract tests**

Add tests asserting that `SYSTEM_PROMPT` requires the language of the user's most recent message and contains no Brazilian Portuguese requirement; that `SEARCH_TOOL` exposes only the English names; that `_execute_tool` accepts `query` and returns English payload keys/messages; and that both vision prompts are English while transcription preserves the original language.

- [ ] **Step 2: Run the tests and verify they fail**

Run: `python -m pytest tests/test_ai_localization.py -v`
Expected: failures on the Portuguese prompt, `buscar_no_documento`, and `consulta` contracts.

- [ ] **Step 3: Translate the prompts and tool contract**

Rewrite the chat rules in English, including: answer in the user's latest language; use only retrieved facts; state in that same language when no answer is found; retain plain-text responses and citations. Rename the tool and arguments, translate tool errors/warnings and fallback context, and update related docstrings/log messages. Rewrite vision prompts in English, preserve transcription source language, use the English `NO_FIGURES` marker, and translate provider errors.

- [ ] **Step 4: Run the focused tests**

Run: `python -m pytest tests/test_ai_localization.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/services/agent.py app/services/vision.py tests/test_ai_localization.py
git commit -m "refactor: localize AI prompts and tools in English"
```

### Task 2: English Backend Text and Docstrings

**Files:**
- Modify: `app/__init__.py`, `app/main.py`, `app/config.py`
- Modify: `app/api/chat.py`, `app/api/documents.py`, `app/api/health.py`, `app/api/sessions.py`
- Modify: `app/schemas/chat.py`, `app/schemas/common.py`, `app/schemas/documents.py`, `app/schemas/sessions.py`
- Modify: `app/services/embedding_client.py`, `app/services/ingestion.py`, `app/services/llm_client.py`, `app/services/ocr.py`, `app/services/page_extraction.py`, `app/services/page_plan.py`, `app/services/pdf_loader.py`, `app/services/rendering.py`, `app/services/retriever.py`, `app/services/sessions.py`
- Modify: `tests/test_config_vision.py`, `tests/test_endpoints.py`, `tests/test_ingestion.py`, `tests/test_sessions.py`

**Interfaces:**
- Consumes: no new interfaces.
- Preserves: response shapes, error codes, routes, status/stage values, and `ReindexRequest.todos`.

- [ ] **Step 1: Add failing assertions for English user-facing errors**

Assert representative upload, configuration, session, and ingestion errors in English. Update tests that deliberately match an old Portuguese error substring so they describe the new contract rather than merely renaming assertions without a red run.

- [ ] **Step 2: Run focused tests and verify the new assertions fail**

Run: `python -m pytest tests/test_config_vision.py tests/test_endpoints.py tests/test_ingestion.py tests/test_sessions.py -v`
Expected: failures where English error messages are asserted.

- [ ] **Step 3: Translate backend text**

Translate all Portuguese docstrings, route/schema descriptions, examples, logs, exceptions, and provider errors in the listed files. Keep machine values such as `pronto`, `processando`, `desatualizado`, and `todos` unchanged; where prose mentions them, explain them in English while retaining the literal value.

- [ ] **Step 4: Run focused tests and scan Python docstrings**

Run: `python -m pytest tests/test_config_vision.py tests/test_endpoints.py tests/test_ingestion.py tests/test_sessions.py -v`
Expected: PASS.
Run an AST-based scan of `app/` and `tests/` docstrings for remaining Portuguese-specific words/accents; inspect any match that is a documented literal rather than prose.

- [ ] **Step 5: Commit**

```bash
git add app tests/test_config_vision.py tests/test_endpoints.py tests/test_ingestion.py tests/test_sessions.py
git commit -m "refactor: translate backend text to English"
```

### Task 3: English Frontend and Documentation

**Files:**
- Modify: `templates/index.html`
- Modify: `static/js/app.js`
- Modify: `README.md`
- Modify: `docs/ARCHITECTURE.md`
- Modify: `tests/test_endpoints.py`

**Interfaces:**
- Consumes: existing Portuguese backend status/stage values and English backend errors.
- Produces: English labels mapped from those unchanged values; no API shape changes.

- [ ] **Step 1: Write failing frontend contract assertions**

Extend the root/static endpoint tests to assert `<html lang="en">`, English title and primary controls, English source/status labels, and `en-US` date formatting. Include a representative check that raw `pronto` is not used as the visible status label.

- [ ] **Step 2: Run the frontend assertions and verify they fail**

Run: `python -m pytest tests/test_endpoints.py -v`
Expected: failures on `pt-BR` and Portuguese interface copy.

- [ ] **Step 3: Translate the frontend**

Translate template copy, accessibility text, JavaScript messages/comments, modal text, progress notes, errors, and confirmations. Add explicit English status labels instead of rendering `doc.status` directly. Preserve element IDs, CSS classes, request bodies, event handling, and status comparisons.

- [ ] **Step 4: Update behavior documentation**

Change the English README and architecture overview from Portuguese-only answers to answers in the user's language. Keep `README.pt-BR.md` as the intentional Portuguese documentation variant.

- [ ] **Step 5: Run the complete verification suite**

Run: `python -m pytest tests/test_endpoints.py -v`
Expected: PASS.
Run: `python -m pytest tests/ -v`
Expected: all tests PASS; OCR tests may skip only under their existing dependency condition.
Run: `git diff --check`
Expected: no whitespace errors.

- [ ] **Step 6: Commit**

```bash
git add templates/index.html static/js/app.js README.md docs/ARCHITECTURE.md tests/test_endpoints.py
git commit -m "refactor: translate frontend to English"
```
