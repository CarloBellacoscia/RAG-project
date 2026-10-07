"""Tracing minimo: eventi `span` nel log JSON, correlati da `request_id` (`app.core.observability.tracing`)."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.generation.schema import FallbackSuggestion, QueryTiming, RagAnswer
from app.core.observability.logging import configure_logging
from app.core.observability.tracing import span, trace
from app.main import app


@pytest.fixture(autouse=True)
def close_file_handlers():
    yield
    configure_logging(log_file="")


def _events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _spans(path: Path) -> list[dict]:
    return [e for e in _events(path) if e["event"] == "span"]


def test_span_outside_a_trace_writes_nothing(tmp_path: Path) -> None:
    log_file = tmp_path / "app.jsonl"
    configure_logging(log_file=log_file)
    with span("retrieval") as fase:
        fase["n"] = 3
    assert not log_file.exists() or _spans(log_file) == []


def test_nested_spans_share_the_request_id_and_point_to_their_parent(tmp_path: Path) -> None:
    log_file = tmp_path / "app.jsonl"
    configure_logging(log_file=log_file)
    with trace("req-1", "query", route="/api/query"):
        with span("retrieval"):
            pass
        with span("generation", n_chunks=3) as fase:
            fase["ttft_seconds"] = 0.25
    by_name = {s["span"]: s for s in _spans(log_file)}
    assert set(by_name) == {"query", "retrieval", "generation"}
    assert {s["request_id"] for s in by_name.values()} == {"req-1"}
    assert by_name["query"]["parent_span_id"] is None and by_name["query"]["route"] == "/api/query"
    assert by_name["retrieval"]["parent_span_id"] == by_name["query"]["span_id"]
    assert by_name["generation"]["parent_span_id"] == by_name["query"]["span_id"]
    assert by_name["generation"]["n_chunks"] == 3 and by_name["generation"]["ttft_seconds"] == 0.25
    assert all(s["status"] == "ok" and s["duration_seconds"] >= 0 for s in by_name.values())
    assert len({s["span_id"] for s in by_name.values()}) == 3


def test_a_failing_span_is_marked_error_and_the_exception_goes_on(tmp_path: Path) -> None:
    log_file = tmp_path / "app.jsonl"
    configure_logging(log_file=log_file)
    with pytest.raises(RuntimeError):
        with trace("req-2", "query"):
            with span("generation"):
                raise RuntimeError("ollama giù")
    by_name = {s["span"]: s for s in _spans(log_file)}
    assert by_name["generation"]["status"] == "error" and by_name["query"]["status"] == "error"


def test_each_trace_is_independent(tmp_path: Path) -> None:
    log_file = tmp_path / "app.jsonl"
    configure_logging(log_file=log_file)
    with trace("req-a", "query"):
        pass
    with trace("req-b", "query"):
        with span("rerank"):
            pass
    spans = _spans(log_file)
    assert [s["request_id"] for s in spans if s["span"] == "rerank"] == ["req-b"]
    assert all(s["parent_span_id"] is None for s in spans if s["span"] == "query")


def test_query_route_writes_phase_spans_with_the_request_id_of_the_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_answer(question: str, **kwargs: object) -> RagAnswer:
        with span("retrieval"):
            pass
        return RagAnswer(
            answer_text="Non trovo la risposta.",
            fallback=FallbackSuggestion(related_faqs=[], reason="low_confidence"),
            retrieved_chunks=[],
            confidence=0.0,
            timing=QueryTiming(retrieval_seconds=0.1, e2e_seconds=0.2),
        )

    monkeypatch.setattr("app.api.routes.query.answer_query", fake_answer)
    log_file = tmp_path / "app.jsonl"
    configure_logging(log_file=log_file)
    client = TestClient(app)

    assert client.post("/api/query", json={"question": "Come cambio il rotolo?"}).status_code == 200

    events = _events(log_file)
    received = next(e for e in events if e["event"] == "query_received")
    spans = [e for e in events if e["event"] == "span"]
    assert {s["span"] for s in spans} == {"query", "retrieval"}
    assert {s["request_id"] for s in spans} == {received["request_id"]}
