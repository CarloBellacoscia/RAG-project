"""Audit delle risposte su SQLite (`audit_log`, stesso database dell'ingestion), scritto da `/api/query` e da `/chat`."""
import json
import sqlite3
from datetime import datetime, timezone

import structlog

from app.core.config import Settings, get_settings
from app.core.generation.schema import RagAnswer
from app.core.ingestion.db import get_connection
from app.core.ingestion.indexing import get_chroma_collection

logger = structlog.get_logger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    query TEXT NOT NULL,
    chunk_ids TEXT NOT NULL,
    doc_versions TEXT NOT NULL,
    confidence REAL NOT NULL,
    is_fallback INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
"""

# Colonne aggiunte dopo la prima versione: le basi esistenti le ricevono con ALTER TABLE.
_EXTRA_COLUMNS = {
    "source": "TEXT",
    "fallback_reason": "TEXT",
    "chunk_scores": "TEXT",
    "cited_pages": "TEXT",
    "model": "TEXT",
    "e2e_seconds": "REAL",
}


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA)
    existing = {row[1] for row in conn.execute("PRAGMA table_info(audit_log)")}
    for name, sql_type in _EXTRA_COLUMNS.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE audit_log ADD COLUMN {name} {sql_type}")


def record_query_audit(
    request_id: str,
    query: str,
    chunk_ids: list[str],
    doc_versions: list[str],
    confidence: float,
    is_fallback: bool,
    created_at: str,
    settings: Settings | None = None,
    *,
    source: str | None = None,
    fallback_reason: str | None = None,
    chunk_scores: dict[str, float] | None = None,
    cited_pages: list[str] | None = None,
    model: str | None = None,
    e2e_seconds: float | None = None,
) -> None:
    """Registra una risposta e i chunk consultati."""
    settings = settings or get_settings()
    conn = get_connection(settings)
    try:
        _ensure_schema(conn)
        conn.execute(
            """
            INSERT INTO audit_log (request_id, query, chunk_ids, doc_versions, confidence, is_fallback, created_at,
                                   source, fallback_reason, chunk_scores, cited_pages, model, e2e_seconds)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request_id,
                query,
                json.dumps(chunk_ids),
                json.dumps(doc_versions),
                confidence,
                int(is_fallback),
                created_at,
                source,
                fallback_reason,
                json.dumps(chunk_scores) if chunk_scores is not None else None,
                json.dumps(cited_pages) if cited_pages is not None else None,
                model,
                e2e_seconds,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def resolve_doc_versions(chunk_ids: list[str]) -> list[str]:
    """Versioni documento dei chunk recuperati, lette dai metadati di Chroma."""
    if not chunk_ids:
        return []
    collection = get_chroma_collection()
    got = collection.get(ids=chunk_ids, include=["metadatas"])
    return sorted({meta.get("doc_version", "?") for meta in got["metadatas"]})


def audit_answer(request_id: str, query: str, answer: RagAnswer, source: str) -> None:
    """Scrive la riga di audit di una risposta (`source`: "api" o "chat"); un errore si logga e non blocca la risposta."""
    try:
        chunk_ids = [c.chunk_id for c in answer.retrieved_chunks]
        fallback = answer.fallback
        record_query_audit(
            request_id=request_id,
            query=query,
            chunk_ids=chunk_ids,
            doc_versions=resolve_doc_versions(chunk_ids),
            confidence=answer.confidence,
            is_fallback=fallback is not None,
            created_at=datetime.now(timezone.utc).isoformat(),
            source=source,
            fallback_reason=fallback.reason if fallback else None,
            chunk_scores={c.chunk_id: round(c.score, 4) for c in answer.retrieved_chunks},
            cited_pages=sorted({f"{c.document} p.{c.page}" for c in answer.citations}),
            model=get_settings().ollama_model,
            e2e_seconds=answer.timing.e2e_seconds if answer.timing else None,
        )
    except Exception:
        logger.exception("audit_failed", request_id=request_id, source=source)
