"""Elenco dei manuali e filtro modello/versione (`retrieval.document_scope`, `GET /api/documents`)."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.generation import rag_pipeline
from app.core.ingestion.db import get_connection, record_ingestion
from app.core.retrieval.document_scope import list_documents, resolve_model_filter, scope_results
from app.core.retrieval.hybrid_retrieval import RetrievedChunk
from app.main import app

client = TestClient(app)


def _register(doc_id: str, version: str, ingested_at: str, file_name: str | None = None) -> None:
    conn = get_connection()
    record_ingestion(conn, doc_id, version, "hash", ingested_at, Path(file_name or f"{doc_id}-manuale.pdf"))
    conn.close()


def _chunk(chunk_id: str, doc_id: str, version: str = "1") -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, text="t", metadata={"doc_id": doc_id, "doc_version": version}, score=0.5)


@pytest.fixture
def two_manuals() -> None:
    _register("printf", "1", "2026-09-27T20:00:00+00:00")
    _register("altro", "3", "2026-09-28T20:00:00+00:00", "altro-modello.pdf")


def test_list_documents_has_the_latest_version_of_each_manual(two_manuals) -> None:
    _register("printf", "2", "2026-09-30T20:00:00+00:00")

    docs = {d.doc_id: d for d in list_documents()}

    assert set(docs) == {"altro", "printf"}
    assert docs["printf"].doc_version == "2"
    assert docs["printf"].file_name == "printf-manuale.pdf"
    assert "PRINT! F" in docs["printf"].modelli  # da documents.yaml


@pytest.mark.parametrize("wanted", ["printf", "PRINT! F", "rch print f", "Print F"])
def test_model_filter_matches_ids_and_names_without_punctuation(two_manuals, wanted: str) -> None:
    assert resolve_model_filter(wanted) == {"printf"}


@pytest.mark.parametrize("wanted", [None, "", "  ", "xx", "modello inesistente"])
def test_model_filter_without_a_match_is_empty(two_manuals, wanted) -> None:
    assert resolve_model_filter(wanted) == set()


def test_scope_keeps_only_the_chosen_manual_and_its_latest_version(two_manuals) -> None:
    _register("printf", "2", "2026-09-30T20:00:00+00:00")
    results = [_chunk("a", "printf", "2"), _chunk("b", "altro", "3"), _chunk("old", "printf", "1")]

    assert [c.chunk_id for c in scope_results(results, {"printf"})] == ["a"]
    assert [c.chunk_id for c in scope_results(results, set())] == ["a", "b"]  # senza filtro, solo la versione più recente
    assert [c.chunk_id for c in scope_results(results)] == ["a", "b"]


def test_scope_keeps_chunks_of_unregistered_documents() -> None:
    results = [_chunk("a", "sconosciuto")]
    assert scope_results(results, set()) == results


def test_documents_route_lists_the_manuals(two_manuals) -> None:
    response = client.get("/api/documents")

    assert response.status_code == 200
    by_id = {d["doc_id"]: d for d in response.json()}
    assert by_id["printf"]["pdf_url"] == "/api/documents/printf"
    assert by_id["printf"]["edizione"].startswith("Rev.00")
    assert by_id["altro"]["file_name"] == "altro-modello.pdf"


def _patch_two_manual_retrieval(monkeypatch, chunks: list[RetrievedChunk]) -> None:
    monkeypatch.setattr(rag_pipeline, "search_query", lambda q, settings=None: q)
    monkeypatch.setattr(rag_pipeline, "hybrid_retrieve", lambda q, settings=None: chunks)
    monkeypatch.setattr(rag_pipeline, "find_clarification", lambda q, ranked, settings=None: None)
    monkeypatch.setattr(rag_pipeline, "extract_error_code", lambda q: None)
    monkeypatch.setattr(rag_pipeline, "try_message_lookup", lambda q, settings=None: None)
    monkeypatch.setattr(rag_pipeline, "try_label_lookup", lambda q, settings=None: None)
    monkeypatch.setattr(rag_pipeline, "rerank", lambda q, results, top_k=None, settings=None: [(c, 0.9) for c in results])


def test_model_filter_resolves_a_disambiguation_between_manuals(two_manuals, monkeypatch) -> None:
    chunks = [_chunk("a", "printf"), _chunk("b", "altro", "3")]
    _patch_two_manual_retrieval(monkeypatch, chunks)

    unfiltered = rag_pipeline.retrieve_and_rank("come cambio il rotolo", get_settings())
    filtered = rag_pipeline.retrieve_and_rank("come cambio il rotolo", get_settings(), model_filter="PRINT! F")

    assert unfiltered.decision == "disambiguation"
    assert filtered.decision == "answer"
    assert [c.chunk_id for c, _ in filtered.ranked] == ["a"]
    assert filtered.scope_note is None


def test_unknown_model_filter_searches_everything_and_says_so(two_manuals, monkeypatch) -> None:
    chunks = [_chunk("a", "printf")]
    _patch_two_manual_retrieval(monkeypatch, chunks)

    retrieval = rag_pipeline.retrieve_and_rank("come cambio il rotolo", get_settings(), model_filter="Modello Zeta 9")

    assert retrieval.decision == "answer"
    assert "Modello Zeta 9" in retrieval.scope_note
    assert rag_pipeline._query_notes(retrieval, get_settings()) == [retrieval.scope_note]
    assert not rag_pipeline._unknown_code(retrieval)  # la nota del filtro non diventa una nota al modello
