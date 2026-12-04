# English Localization Design

## Intent

Make Scholia's interface and AI-facing implementation text English while allowing the chat model to answer in the language of the user instead of always answering in Brazilian Portuguese.

## Goals

- Write all Python docstrings, chat and vision prompts, AI tool schemas, tool arguments, and tool result messages in English.
- Rename the document search tool to `search_documents`, with `query` and `document_id` arguments and English result keys.
- Instruct the chat model to use the language of the user's most recent message, including when reporting that no supporting passage was found.
- Translate all visible frontend copy, accessibility labels, dates, and backend errors displayed by the frontend into English.
- Translate OpenAPI descriptions and schema examples for consistency with the English interface.
- Preserve the existing citation, grounding, streaming, and document-scope behavior.

## Constraints and Non-Goals

- Keep existing routes, error codes, database values, and document status/stage enum values unchanged for compatibility. Map those values to English labels in the frontend.
- Keep the existing `todos` reindex request field for API compatibility, but describe it in English.
- Do not translate the intentionally Portuguese `README.pt-BR.md`.
- Vision transcription must preserve the source document's original language; translating source material would damage retrieval fidelity.
- Do not add a runtime language selector: language follows each user's latest message automatically.

## Implementation Choices

- Use `search_documents` as the tool name and `query`/`document_id` as its parameters.
- Use `results`, `total`, `warning`, and `error` in tool payloads.
- Use `en` for the HTML document language and `en-US` for frontend date formatting.
- Update the English README and architecture documentation to describe language-following responses.
