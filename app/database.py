"""SQLite storage for document metadata, text chunks and chat history.

SQLite is the source of truth for chunk text. ChromaDB only stores the
embedding vectors (and the chunk ids that point back here).
"""
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from app import config


@contextmanager
def connect():
    config.ensure_dirs()
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id          TEXT PRIMARY KEY,
                filename    TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                num_pages   INTEGER NOT NULL,
                num_chunks  INTEGER NOT NULL,
                created_at  TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id          TEXT PRIMARY KEY,
                doc_id      TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                page        INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                text        TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
            CREATE TABLE IF NOT EXISTS messages (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role       TEXT NOT NULL,
                content    TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
            """
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --- documents ---------------------------------------------------------------
def add_document(doc_id: str, filename: str, stored_path: str, num_pages: int, num_chunks: int) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO documents (id, filename, stored_path, num_pages, num_chunks, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (doc_id, filename, stored_path, num_pages, num_chunks, _now()),
        )


def list_documents() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC, rowid DESC").fetchall()
    return [dict(r) for r in rows]


def get_document(doc_id: str) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    return dict(row) if row else None


def delete_document(doc_id: str) -> bool:
    """Delete a document and (via ON DELETE CASCADE) all of its chunks."""
    with connect() as conn:
        cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return cur.rowcount > 0


# --- chunks ------------------------------------------------------------------
def add_chunks(doc_id: str, chunk_ids: list[str], chunks: list[dict]) -> None:
    rows = [
        (cid, doc_id, c["page"], c["chunk_index"], c["text"])
        for cid, c in zip(chunk_ids, chunks)
    ]
    with connect() as conn:
        conn.executemany(
            "INSERT INTO chunks (id, doc_id, page, chunk_index, text) VALUES (?, ?, ?, ?, ?)",
            rows,
        )


def get_all_chunks() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT id, doc_id, text FROM chunks").fetchall()
    return [dict(r) for r in rows]


def get_chunks_by_ids(chunk_ids: list[str]) -> dict[str, dict]:
    """Return {chunk_id: row} including the filename of the parent document."""
    if not chunk_ids:
        return {}
    placeholders = ",".join("?" for _ in chunk_ids)
    with connect() as conn:
        rows = conn.execute(
            f"SELECT c.id, c.doc_id, c.page, c.chunk_index, c.text, d.filename "
            f"FROM chunks c JOIN documents d ON d.id = c.doc_id "
            f"WHERE c.id IN ({placeholders})",
            chunk_ids,
        ).fetchall()
    return {r["id"]: dict(r) for r in rows}


# --- chat history ------------------------------------------------------------
def add_message(session_id: str, role: str, content: str) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (session_id, role, content, _now()),
        )


def get_history(session_id: str, limit: int = 6) -> list[dict]:
    """Return the last `limit` messages, oldest first."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def clear_history(session_id: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
