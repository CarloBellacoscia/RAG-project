"""Log strutturato su file (`configure_logging`) e eventi condivisi da `/api/query` e `/chat`."""
import json
from pathlib import Path

import pytest
import structlog
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.generation.schema import FallbackSuggestion, QueryTiming, RagAnswer, RetrievedChunkScore
from app.core.observability import logging as rag_logging
from app.core.observability.logging import configure_logging
from app.main import app


@pytest.fixture(autouse=True)
def close_file_handlers():
    """Chiude il file di log a fine test (su Windows tmp_path non si cancella con un file aperto)."""
    yield
    configure_logging(log_file="")


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_event_is_written_to_file_as_json_with_unescaped_accents(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "app.jsonl"  # la cartella non esiste: viene creata
    configure_logging(log_file=log_file)
    structlog.get_logger("test").info("evento_di_prova", messaggio="l'ora è già cambiata")
    [record] = _lines(log_file)
    assert record["event"] == "evento_di_prova"
    assert record["messaggio"] == "l'ora è già cambiata"
    assert "è" in log_file.read_text(encoding="utf-8")  # non "è"
    assert "timestamp" in record


def test_empty_log_file_setting_creates_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    configure_logging(log_file="")
    structlog.get_logger("test").info("evento")
    assert not (tmp_path / "logs").exists()


def test_configuring_twice_does_not_duplicate_lines(tmp_path: Path) -> None:
    log_file = tmp_path / "app.jsonl"
    configure_logging(log_file=log_file)
    configure_logging(log_file=log_file)
    structlog.get_logger("test").info("una_volta")
    assert len(_lines(log_file)) == 1


def test_stdout_can_be_disabled_and_events_still_reach_the_file(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    log_file = tmp_path / "app.jsonl"
    configure_logging(log_file=log_file, to_stdout=False)
    structlog.get_logger("test").info("solo_file")
    assert capsys.readouterr().out == ""
    assert [r["event"] for r in _lines(log_file)] == ["solo_file"]


def test_file_rotates_at_the_configured_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_MAX_BYTES", "300")
    monkeypatch.setenv("LOG_BACKUP_COUNT", "2")
    get_settings.cache_clear()
    log_file = tmp_path / "app.jsonl"
    configure_logging(log_file=log_file)
    for i in range(30):
        structlog.get_logger("test").info("evento", n=i, riempitivo="x" * 40)
    assert (tmp_path / "app.jsonl.1").exists()
    assert not (tmp_path / "app.jsonl.3").exists()  # backup_count = 2


def _fallback_answer() -> RagAnswer:
    return RagAnswer(
        answer_text="Non trovo la risposta.",
        fallback=FallbackSuggestion(related_faqs=["2.1 Sostituzione del rotolo"], reason="low_confidence"),
        retrieved_chunks=[RetrievedChunkScore(chunk_id="abc123", score=0.12)],
        confidence=0.0,
        timing=QueryTiming(retrieval_seconds=0.1234567, e2e_seconds=0.5),
    )


def test_query_and_chat_log_received_and_answered_with_the_same_request_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.api.routes.query.answer_query", lambda question, **kwargs: _fallback_answer())
    monkeypatch.setattr("app.frontend.routes.answer_query", lambda question, **kwargs: _fallback_answer())
    monkeypatch.setattr("app.frontend.routes.get_chunk_detail", lambda chunk_id: None)
    log_file = tmp_path / "app.jsonl"
    configure_logging(log_file=log_file)
    client = TestClient(app)  # senza context manager: niente avvio/precaricamento dei modelli

    assert client.post("/api/query", json={"question": "Come cambio il rotolo?"}).status_code == 200
    assert client.post("/chat", data={"question": "Come cambio il rotolo?"}).status_code == 200

    by_event: dict[str, dict] = {r["event"]: r for r in _lines(log_file)}
    for received, answered in (("query_received", "query_answered"), ("chat_received", "chat_answered")):
        assert by_event[received]["request_id"] == by_event[answered]["request_id"]
        assert by_event[received]["question"] == "Come cambio il rotolo?"
        assert by_event[answered]["is_fallback"] is True
        assert by_event[answered]["fallback_reason"] == "low_confidence"
        assert by_event[answered]["chunk_ids"] == ["abc123"]
        assert by_event[answered]["retrieval_seconds"] == 0.123
        assert by_event[answered]["model"] == get_settings().ollama_model
    assert by_event["query_received"]["request_id"] != by_event["chat_received"]["request_id"]


def test_chat_logs_failure_and_reraises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(question: str, **kwargs: object) -> RagAnswer:
        raise RuntimeError("ollama giù")

    monkeypatch.setattr("app.frontend.routes.answer_query", boom)
    log_file = tmp_path / "app.jsonl"
    configure_logging(log_file=log_file)
    client = TestClient(app, raise_server_exceptions=False)

    assert client.post("/chat", data={"question": "x"}).status_code == 500
    records = [r for r in _lines(log_file) if r["event"] != "span"]  # gli span sono in test_tracing
    assert [r["event"] for r in records] == ["chat_received", "chat_failed"]
    assert "RuntimeError: ollama giù" in records[1]["exception"]


def test_logging_module_exposes_the_file_logger_name() -> None:
    # Il nome è parte del contratto con gli script che vogliono allegare un handler proprio.
    assert rag_logging.FILE_LOGGER_NAME == "rag.events"
