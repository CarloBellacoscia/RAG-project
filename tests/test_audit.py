"""Audit SQLite: scritto da `/api/query` e da `/chat`, con i campi di tracciabilità e migrazione delle basi vecchie."""
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.generation.schema import FallbackSuggestion, QueryTiming, RagAnswer, RetrievedChunkScore
from app.core.observability import audit
from app.main import app


def _answer() -> RagAnswer:
    return RagAnswer(
        answer_text="Non trovo la risposta.",
        fallback=FallbackSuggestion(related_faqs=[], reason="low_confidence"),
        retrieved_chunks=[RetrievedChunkScore(chunk_id="abc123", score=0.123456)],
        confidence=0.12,
        timing=QueryTiming(retrieval_seconds=0.1, e2e_seconds=0.5),
    )


def _rows() -> list[sqlite3.Row]:
    conn = sqlite3.connect(get_settings().sqlite_db_path)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute("SELECT * FROM audit_log ORDER BY id").fetchall()
    finally:
        conn.close()


@pytest.fixture(autouse=True)
def fake_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit, "resolve_doc_versions", lambda chunk_ids: ["v1"])


def test_query_and_chat_both_write_an_audit_row(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.api.routes.query.answer_query", lambda question, **kwargs: _answer())
    monkeypatch.setattr("app.frontend.routes.answer_query", lambda question, **kwargs: _answer())
    monkeypatch.setattr("app.frontend.routes.get_chunk_detail", lambda chunk_id: None)
    client = TestClient(app)

    assert client.post("/api/query", json={"question": "Come cambio il rotolo?"}).status_code == 200
    assert client.post("/chat", data={"question": "Come cambio il rotolo?"}).status_code == 200

    api_row, chat_row = _rows()
    assert (api_row["source"], chat_row["source"]) == ("api", "chat")
    for row in (api_row, chat_row):
        assert row["query"] == "Come cambio il rotolo?"
        assert json.loads(row["chunk_ids"]) == ["abc123"]
        assert json.loads(row["chunk_scores"]) == {"abc123": 0.1235}
        assert json.loads(row["doc_versions"]) == ["v1"]
        assert row["is_fallback"] == 1
        assert row["fallback_reason"] == "low_confidence"
        assert row["model"] == get_settings().ollama_model
        assert row["e2e_seconds"] == 0.5
    assert api_row["request_id"] != chat_row["request_id"]


def test_audit_failure_does_not_break_the_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(**kwargs: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("app.frontend.routes.answer_query", lambda question, **kwargs: _answer())
    monkeypatch.setattr("app.frontend.routes.get_chunk_detail", lambda chunk_id: None)
    monkeypatch.setattr(audit, "record_query_audit", boom)

    assert TestClient(app).post("/chat", data={"question": "x"}).status_code == 200


def test_old_audit_table_gets_the_new_columns() -> None:
    conn = sqlite3.connect(get_settings().sqlite_db_path)
    conn.executescript(
        """
        CREATE TABLE audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL, query TEXT NOT NULL,
            chunk_ids TEXT NOT NULL, doc_versions TEXT NOT NULL, confidence REAL NOT NULL,
            is_fallback INTEGER NOT NULL, created_at TEXT NOT NULL
        );
        INSERT INTO audit_log (request_id, query, chunk_ids, doc_versions, confidence, is_fallback, created_at)
        VALUES ('old', 'vecchia', '[]', '[]', 0.0, 1, '2026-09-01T00:00:00');
        """
    )
    conn.commit()
    conn.close()

    audit.audit_answer("new", "nuova", _answer(), source="chat")

    old, new = _rows()
    assert old["source"] is None and old["query"] == "vecchia"
    assert new["source"] == "chat"
