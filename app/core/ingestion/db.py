"""Tabelle SQLite dell'ingestion: registro dei documenti e lookup dei codici errore."""
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from app.core.config import Settings, get_settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT NOT NULL,
    doc_version TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    ingested_at TEXT NOT NULL,
    file_name TEXT,
    source_path TEXT,
    PRIMARY KEY (doc_id, doc_version)
);

CREATE TABLE IF NOT EXISTS error_lookup (
    code TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    PRIMARY KEY (code, chunk_id)
);
"""


def get_connection(settings: Settings | None = None) -> sqlite3.Connection:
    """Apre (creando se necessario) la connessione al database SQLite di ingestion."""
    settings = settings or get_settings()
    db_path = Path(settings.sqlite_db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(_SCHEMA)
    _add_missing_columns(conn)
    return conn


# Colonne aggiunte dopo la prima versione: `CREATE TABLE IF NOT EXISTS` non le crea in un database esistente
_ADDED_COLUMNS = {"documents": {"file_name": "TEXT", "source_path": "TEXT"}}


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    for table, columns in _ADDED_COLUMNS.items():
        present = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, sql_type in columns.items():
            if name not in present:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")
    conn.commit()


def get_ingested_hash(conn: sqlite3.Connection, doc_id: str, doc_version: str) -> str | None:
    """Ritorna l'hash contenuto dell'ultima ingestion registrata per doc_id/version, se presente."""
    row = conn.execute(
        "SELECT content_hash FROM documents WHERE doc_id = ? AND doc_version = ?",
        (doc_id, doc_version),
    ).fetchone()
    return row[0] if row else None


def record_ingestion(
    conn: sqlite3.Connection,
    doc_id: str,
    doc_version: str,
    content_hash: str,
    ingested_at: str,
    source_path: Path,
) -> None:
    """Registra (upsert) l'esito di un'ingestion per doc_id/version, con il file PDF di origine."""
    conn.execute(
        """
        INSERT INTO documents (doc_id, doc_version, content_hash, ingested_at, file_name, source_path)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(doc_id, doc_version) DO UPDATE SET
            content_hash = excluded.content_hash,
            ingested_at = excluded.ingested_at,
            file_name = excluded.file_name,
            source_path = excluded.source_path
        """,
        (doc_id, doc_version, content_hash, ingested_at, source_path.name, str(source_path.resolve())),
    )
    conn.commit()


@dataclass
class DocumentFile:
    """Il PDF di un documento indicizzato: nome da mostrare nelle citazioni e percorso su disco."""

    doc_id: str
    doc_version: str
    file_name: str
    source_path: Path


def get_document_file(doc_id: str, settings: Settings | None = None) -> DocumentFile | None:
    """Il PDF dell'ultima versione indicizzata di `doc_id`, o `None` se non è registrato."""
    conn = get_connection(settings)
    try:
        row = conn.execute(
            """
            SELECT doc_version, file_name, source_path FROM documents
            WHERE doc_id = ? AND file_name IS NOT NULL
            ORDER BY ingested_at DESC LIMIT 1
            """,
            (doc_id,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    return DocumentFile(doc_id=doc_id, doc_version=row[0], file_name=row[1], source_path=Path(row[2]))


def record_error_lookup(conn: sqlite3.Connection, entries: list[tuple[str, str]]) -> None:
    """Popola la tabella error_lookup(code, chunk_id) con le coppie fornite."""
    conn.executemany(
        "INSERT OR IGNORE INTO error_lookup (code, chunk_id) VALUES (?, ?)",
        entries,
    )
    conn.commit()
