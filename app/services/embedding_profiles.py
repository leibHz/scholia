"""
Text formatting profiles for embedding models.

Model families expect different formats for queries and documents. This
difference is the most important part of retrieval: document chunks are
indexed with format_document, and questions are embedded with format_query.

- qwen3 (Qwen3-Embedding): a task instruction plus "Query:" on the query side;
  documents are plain text, with no instruction. The official format is a line
  "Instruct: {task}" followed by "Query:{query}" with no space after "Query:".
- e5 (the E5 family, and NVIDIA Nemotron Embed, which uses the same format):
  "query: " on queries and "passage: " on documents.
- none: no prefix in any case (for example OpenAI text-embedding-3).
"""

from __future__ import annotations


class EmbeddingProfile:
    """Common formatting interface for queries and documents."""

    name: str = "none"

    def format_query(self, text: str) -> str:
        raise NotImplementedError

    def format_document(self, text: str) -> str:
        raise NotImplementedError


class Qwen3Profile(EmbeddingProfile):
    """Qwen3-Embedding: instruction on the query, no prefix on documents."""

    name = "qwen3"

    def __init__(self, task: str) -> None:
        self.task = task

    def format_query(self, text: str) -> str:
        return f"Instruct: {self.task}\nQuery:{text}"

    def format_document(self, text: str) -> str:
        return text


class E5Profile(EmbeddingProfile):
    """E5 family and NVIDIA Nemotron Embed: query: and passage: prefixes."""

    name = "e5"

    def format_query(self, text: str) -> str:
        return "query: " + text

    def format_document(self, text: str) -> str:
        return "passage: " + text


class NoneProfile(EmbeddingProfile):
    """No prefix: for models that expect no special format."""

    name = "none"

    def format_query(self, text: str) -> str:
        return text

    def format_document(self, text: str) -> str:
        return text


_PROFILES = {"qwen3": Qwen3Profile, "e5": E5Profile, "none": NoneProfile}


def get_profile(name: str, task: str = "") -> EmbeddingProfile:
    """Builds the profile from its name; raises ValueError for unknown names."""
    key = (name or "").strip().lower()
    cls = _PROFILES.get(key)
    if cls is None:
        raise ValueError(
            f"Perfil de embedding desconhecido: {name!r} (use qwen3, e5 ou none)"
        )
    if cls is Qwen3Profile:
        return Qwen3Profile(task)
    return cls()
