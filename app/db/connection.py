"""
SQLite access with dedicated connections and PRAGMA foreign_keys = ON.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any, Callable

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def _migrate(conn: sqlite3.Connection) -> None:
    """Adds columns introduced after a database was created (CREATE TABLE IF NOT EXISTS skips them)."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(documents)")}
    added = {
        "extraction_report": "TEXT",
        "stage": "TEXT",
        "progress_current": "INTEGER",
        "progress_total": "INTEGER",
        "indexed_at": "TEXT",
    }
    for name, sql_type in added.items():
        if name not in columns:
            conn.execute(f"ALTER TABLE documents ADD COLUMN {name} {sql_type}")


class Database:
    """Database wrapper: path, schema creation, and execution in a thread."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30.0)
        conn.row_factory = sqlite3.Row  # acesso a colunas por nome
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def init_schema(self) -> None:
        """Creates the directory, enables WAL, and applies the schema (idempotent)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        schema = SCHEMA_PATH.read_text(encoding="utf-8")
        conn = self.connect()
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(schema)
            _migrate(conn)
            conn.commit()
        finally:
            conn.close()

    def call(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        """Runs fn(conn, *args, **kwargs) on a new connection, inside a transaction.

        sqlite3 opens an implicit transaction on the first DML statement, and the commit or rollback
        here closes the whole transaction, so multi-statement writes stay atomic.
        """
        conn = self.connect()
        try:
            result = fn(conn, *args, **kwargs)
            conn.commit()
            return result
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    async def run(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        """Async version of call(): runs in a thread, without blocking the event loop."""
        return await asyncio.to_thread(self.call, fn, *args, **kwargs)
