-- Scholia schema (SQLite), applied at startup when the tables do not exist yet.

CREATE TABLE IF NOT EXISTS documents (
    id               TEXT PRIMARY KEY,          -- UUID
    original_filename TEXT NOT NULL,
    stored_path      TEXT NOT NULL,
    size_bytes       INTEGER NOT NULL DEFAULT 0,
    pages            INTEGER NOT NULL DEFAULT 0,
    status           TEXT NOT NULL DEFAULT 'processando'
                     CHECK (status IN ('processando', 'pronto', 'erro', 'desatualizado')),
    error_message    TEXT,
    extraction_report TEXT,                    -- JSON: OCR and vision results per page
    stage            TEXT,                     -- current ingestion stage
    progress_current INTEGER,                  -- progress inside the current stage
    progress_total   INTEGER,
    indexed_at       TEXT,                     -- when it became searchable (ISO 8601)
    uploaded_at      TEXT NOT NULL              -- ISO 8601
);

CREATE TABLE IF NOT EXISTS chunks (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id          TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page                 INTEGER NOT NULL,      -- 1-based page, for exact citations
    position             INTEGER NOT NULL,      -- order inside the document
    text                 TEXT NOT NULL,
    embedding            BLOB NOT NULL,         -- float32 (numpy tobytes)
    embedding_model      TEXT NOT NULL,
    embedding_dimensions INTEGER NOT NULL,      -- real size of the stored vector
    embedding_profile    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);

-- Chat sessions. A session keeps its messages and the set of documents the
-- model may search. all_documents = 1 means every document (including future
-- uploads); 0 means only the rows in session_documents.
CREATE TABLE IF NOT EXISTS sessions (
    id            TEXT PRIMARY KEY,             -- UUID
    title         TEXT,                         -- NULL until the first exchange is saved
    all_documents INTEGER NOT NULL DEFAULT 1,
    created_at    TEXT NOT NULL,                -- ISO 8601
    updated_at    TEXT NOT NULL                 -- last saved message (ISO 8601)
);

CREATE TABLE IF NOT EXISTS session_documents (
    session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    PRIMARY KEY (session_id, document_id)
);

CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content    TEXT NOT NULL,
    sources    TEXT,                            -- JSON list of sources (assistant only)
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
