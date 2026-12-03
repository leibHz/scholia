"""
Database access functions (repositories).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Iterable, Optional, Sequence

_DOCUMENT_COLUMNS = """
    d.id, d.original_filename, d.stored_path, d.size_bytes, d.pages, d.status,
    d.error_message, d.uploaded_at, d.extraction_report,
    d.stage, d.progress_current, d.progress_total, d.indexed_at,
    COUNT(c.id) AS chunk_count
"""


def insert_document(conn: sqlite3.Connection, record: dict) -> None:
    conn.execute(
        """
        INSERT INTO documents
            (id, original_filename, stored_path, size_bytes, pages, status,
             error_message, uploaded_at)
        VALUES (:id, :original_filename, :stored_path, :size_bytes, :pages,
                :status, :error_message, :uploaded_at)
        """,
        record,
    )


def get_document(conn: sqlite3.Connection, document_id: str) -> Optional[sqlite3.Row]:
    return conn.execute(
        f"""
        SELECT {_DOCUMENT_COLUMNS}
        FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
        WHERE d.id = ?
        GROUP BY d.id
        """,
        (document_id,),
    ).fetchone()


def list_documents(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        f"""
        SELECT {_DOCUMENT_COLUMNS}
        FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
        GROUP BY d.id
        ORDER BY d.uploaded_at DESC
        """
    ).fetchall()


def update_document_status(
    conn: sqlite3.Connection,
    document_id: str,
    status: str,
    error_message: Optional[str] = None,
    pages: Optional[int] = None,
) -> None:
    # a new processing run starts at "iniciando"; leaving "processando" or failing clears the stage
    stage = "iniciando" if status == "processando" else None
    if pages is not None:
        conn.execute(
            "UPDATE documents SET status = ?, error_message = ?, pages = ?, stage = ?, "
            "progress_current = NULL, progress_total = NULL WHERE id = ?",
            (status, error_message, pages, stage, document_id),
        )
    else:
        conn.execute(
            "UPDATE documents SET status = ?, error_message = ?, stage = ?, "
            "progress_current = NULL, progress_total = NULL WHERE id = ?",
            (status, error_message, stage, document_id),
        )


def update_progress(
    conn: sqlite3.Connection,
    document_id: str,
    stage: str,
    current: Optional[int] = None,
    total: Optional[int] = None,
) -> None:
    """Records the current stage and, when known, how far it has got."""
    conn.execute(
        "UPDATE documents SET stage = ?, progress_current = ?, progress_total = ? WHERE id = ?",
        (stage, current, total, document_id),
    )


def replace_chunks_and_set_ready(
    conn: sqlite3.Connection,
    document_id: str,
    pages: int,
    chunks: Iterable[Any],
    report: Optional[dict] = None,
) -> int:
    """Rewrites the chunks and marks the document 'pronto' in a single, atomic transaction.

    Deleting, inserting, and updating in the same transaction guarantees that a
    failure midway leaves no partial chunks in the database.
    """
    conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
    rows = [
        (
            document_id,
            c.page,
            c.position,
            c.text,
            c.embedding,
            c.embedding_model,
            c.embedding_dimensions,
            c.embedding_profile,
        )
        for c in chunks
    ]
    conn.executemany(
        """
        INSERT INTO chunks
            (document_id, page, position, text, embedding,
             embedding_model, embedding_dimensions, embedding_profile)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    report_json = json.dumps(report, ensure_ascii=False) if report is not None else None
    indexed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn.execute(
        "UPDATE documents SET status = 'pronto', error_message = NULL, pages = ?, "
        "extraction_report = ?, stage = 'pronto', progress_current = NULL, "
        "progress_total = NULL, indexed_at = ? WHERE id = ?",
        (pages, report_json, indexed_at, document_id),
    )
    return len(rows)


def delete_document(conn: sqlite3.Connection, document_id: str) -> bool:
    cur = conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
    return cur.rowcount > 0  # chunks caem via ON DELETE CASCADE


def insert_chunk(conn: sqlite3.Connection, chunk: dict) -> None:
    """Inserts a single chunk (used in tests)."""
    conn.execute(
        """
        INSERT INTO chunks
            (document_id, page, position, text, embedding,
             embedding_model, embedding_dimensions, embedding_profile)
        VALUES (:document_id, :page, :position, :text, :embedding,
                :embedding_model, :embedding_dimensions, :embedding_profile)
        """,
        chunk,
    )


def list_chunks(conn: sqlite3.Connection, document_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM chunks WHERE document_id = ? ORDER BY position",
        (document_id,),
    ).fetchall()


def load_active_chunks(
    conn: sqlite3.Connection, document_ids: Optional[Sequence[str]] = None
) -> list[sqlite3.Row]:
    """Chunks of 'pronto' documents (never outdated, failed, or processing ones).

    document_ids limits the search to those documents. None means every
    document; an empty list means none, so nothing is returned.
    """
    query = """
        SELECT c.id, c.document_id, c.page, c.position, c.text, c.embedding,
               c.embedding_model, c.embedding_dimensions, c.embedding_profile,
               d.original_filename AS filename
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE d.status = 'pronto'
    """
    params: list[Any] = []
    if document_ids is not None:
        ids = list(document_ids)
        if not ids:
            return []
        query += " AND c.document_id IN (%s)" % ",".join("?" * len(ids))
        params.extend(ids)
    query += " ORDER BY c.document_id, c.position"
    return conn.execute(query, params).fetchall()


def mark_documents_outdated(conn: sqlite3.Connection, document_ids: Iterable[str]) -> None:
    for document_id in document_ids:
        conn.execute(
            "UPDATE documents SET status = 'desatualizado' "
            "WHERE id = ? AND status IN ('pronto', 'desatualizado')",
            (document_id,),
        )


def sync_stale_documents(
    conn: sqlite3.Connection,
    current_model: str,
    current_profile: str,
    expected_dimensions: Optional[int],
) -> list[str]:
    """Compares the signature (model, profile, dimension) of the stored vectors
    with the current configuration.

    - A 'pronto' document with a mismatched signature -> 'desatualizado'.
    - A 'desatualizado' document whose signature matches again -> 'pronto'
      (the old vectors are valid again, so no reindexing is needed).

    Returns the ids marked as outdated. Never mixes
    vectors from different models in one search: mismatched documents stay out.
    """
    outdated: list[str] = []
    rows = conn.execute(
        """
        SELECT document_id,
               MIN(embedding_model) AS model,
               MIN(embedding_profile) AS profile,
               MIN(embedding_dimensions) AS dims,
               COUNT(DISTINCT embedding_model || '|' || embedding_profile
                     || '|' || embedding_dimensions) AS signatures
        FROM chunks
        GROUP BY document_id
        """
    ).fetchall()
    for row in rows:
        doc = conn.execute(
            "SELECT status FROM documents WHERE id = ?", (row["document_id"],)
        ).fetchone()
        if doc is None or doc["status"] not in ("pronto", "desatualizado"):
            continue
        mismatch = (
            row["signatures"] > 1
            or row["model"] != current_model
            or row["profile"] != current_profile
            or (
                expected_dimensions is not None
                and row["dims"] != expected_dimensions
            )
        )
        if mismatch and doc["status"] == "pronto":
            conn.execute(
                "UPDATE documents SET status = 'desatualizado' WHERE id = ?",
                (row["document_id"],),
            )
            outdated.append(row["document_id"])
        elif not mismatch and doc["status"] == "desatualizado":
            conn.execute(
                "UPDATE documents SET status = 'pronto', error_message = NULL WHERE id = ?",
                (row["document_id"],),
            )
    return outdated


def count_documents_by_status(conn: sqlite3.Connection) -> dict:
    counts = {
        "total": 0,
        "processando": 0,
        "pronto": 0,
        "erro": 0,
        "desatualizado": 0,
    }
    for row in conn.execute("SELECT status, COUNT(*) AS n FROM documents GROUP BY status"):
        counts["total"] += row["n"]
        if row["status"] in counts:
            counts[row["status"]] = row["n"]
    return counts


# ------------------------------ sessions ------------------------------ #

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _session_dicts(conn: sqlite3.Connection, rows: list[sqlite3.Row]) -> list[dict]:
    """Turns session rows into dicts with document_ids (None means all documents)."""
    sessions = [dict(row) for row in rows]
    scoped = [s["id"] for s in sessions if not s["all_documents"]]
    selected: dict[str, list[str]] = {session_id: [] for session_id in scoped}
    if scoped:
        marks = ",".join("?" * len(scoped))
        for row in conn.execute(
            "SELECT session_id, document_id FROM session_documents "
            f"WHERE session_id IN ({marks}) ORDER BY document_id",
            scoped,
        ):
            selected[row["session_id"]].append(row["document_id"])
    for session in sessions:
        session["document_ids"] = (
            None if session.pop("all_documents") else selected[session["id"]]
        )
    return sessions


_SESSION_SELECT = """
    SELECT s.id, s.title, s.all_documents, s.created_at, s.updated_at,
           (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count
    FROM sessions s
"""


def create_session(
    conn: sqlite3.Connection,
    session_id: str,
    title: Optional[str],
    document_ids: Optional[Sequence[str]],
) -> None:
    now = _now()
    conn.execute(
        "INSERT INTO sessions (id, title, all_documents, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (session_id, title, 1 if document_ids is None else 0, now, now),
    )
    for document_id in document_ids or ():
        conn.execute(
            "INSERT OR IGNORE INTO session_documents (session_id, document_id) VALUES (?, ?)",
            (session_id, document_id),
        )


def get_session(conn: sqlite3.Connection, session_id: str) -> Optional[dict]:
    rows = conn.execute(_SESSION_SELECT + " WHERE s.id = ?", (session_id,)).fetchall()
    return _session_dicts(conn, rows)[0] if rows else None


def list_sessions(conn: sqlite3.Connection, limit: int = 100) -> list[dict]:
    """Sessions that have at least one saved message, most recently active first."""
    rows = conn.execute(
        _SESSION_SELECT
        + " WHERE EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id)"
        " ORDER BY s.updated_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return _session_dicts(conn, rows)


def rename_session(conn: sqlite3.Connection, session_id: str, title: str) -> bool:
    cursor = conn.execute("UPDATE sessions SET title = ? WHERE id = ?", (title, session_id))
    return cursor.rowcount > 0


def set_session_documents(
    conn: sqlite3.Connection, session_id: str, document_ids: Optional[Sequence[str]]
) -> bool:
    """None selects every document; a list selects exactly those documents."""
    cursor = conn.execute(
        "UPDATE sessions SET all_documents = ? WHERE id = ?",
        (1 if document_ids is None else 0, session_id),
    )
    if cursor.rowcount == 0:
        return False
    conn.execute("DELETE FROM session_documents WHERE session_id = ?", (session_id,))
    for document_id in document_ids or ():
        conn.execute(
            "INSERT OR IGNORE INTO session_documents (session_id, document_id) VALUES (?, ?)",
            (session_id, document_id),
        )
    return True


def delete_session(conn: sqlite3.Connection, session_id: str) -> bool:
    cursor = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    return cursor.rowcount > 0


def existing_document_ids(conn: sqlite3.Connection, document_ids: Sequence[str]) -> set[str]:
    ids = list(document_ids)
    if not ids:
        return set()
    marks = ",".join("?" * len(ids))
    rows = conn.execute(f"SELECT id FROM documents WHERE id IN ({marks})", ids).fetchall()
    return {row["id"] for row in rows}


def append_exchange(
    conn: sqlite3.Connection,
    session_id: str,
    question: str,
    answer: str,
    sources: Sequence[dict],
    title_candidate: str,
) -> str:
    """Saves a question and its answer together, in the caller's transaction.

    The title is only set when the session has none yet. Raises LookupError if
    the session was deleted while the answer was being generated.
    """
    now = _now()
    cursor = conn.execute(
        "UPDATE sessions SET title = COALESCE(title, ?), updated_at = ? WHERE id = ?",
        (title_candidate, now, session_id),
    )
    if cursor.rowcount == 0:
        raise LookupError(session_id)
    conn.execute(
        "INSERT INTO messages (session_id, role, content, sources, created_at) "
        "VALUES (?, 'user', ?, NULL, ?)",
        (session_id, question, now),
    )
    conn.execute(
        "INSERT INTO messages (session_id, role, content, sources, created_at) "
        "VALUES (?, 'assistant', ?, ?, ?)",
        (
            session_id,
            answer,
            json.dumps(list(sources), ensure_ascii=False) if sources else None,
            now,
        ),
    )
    return conn.execute("SELECT title FROM sessions WHERE id = ?", (session_id,)).fetchone()["title"]


def list_messages(conn: sqlite3.Connection, session_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT id, role, content, sources, created_at FROM messages "
        "WHERE session_id = ? ORDER BY id",
        (session_id,),
    ).fetchall()
    messages = []
    for row in rows:
        message = dict(row)
        message["sources"] = json.loads(message["sources"]) if message["sources"] else []
        messages.append(message)
    return messages


def recent_messages(conn: sqlite3.Connection, session_id: str, limit: int) -> list[dict]:
    """The last `limit` messages, oldest first, as {role, content}."""
    rows = conn.execute(
        "SELECT role, content FROM ("
        "  SELECT id, role, content FROM messages WHERE session_id = ? "
        "  ORDER BY id DESC LIMIT ?"
        ") ORDER BY id ASC",
        (session_id, limit),
    ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in rows]


def purge_empty_sessions(conn: sqlite3.Connection, created_before: str) -> int:
    """Removes sessions with no messages that were created before the cutoff."""
    cursor = conn.execute(
        "DELETE FROM sessions WHERE created_at < ? "
        "AND NOT EXISTS (SELECT 1 FROM messages m WHERE m.session_id = sessions.id)",
        (created_before,),
    )
    return cursor.rowcount
