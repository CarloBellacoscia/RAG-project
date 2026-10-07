"""Nessuna spazzatura intermedia dopo una reingestione: Chroma, BM25, `error_lookup`, immagini, sequenze scartate."""
import json
import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi

import app.core.ingestion.indexing as indexing
from app.core.config import get_settings
from app.core.ingestion.db import get_connection, record_error_lookup
from app.core.ingestion.key_sequences import KeySequenceResult
from app.core.ingestion.pipeline import _record_rejected_key_sequences


class FakeCollection:
    """Sostituisce la collection Chroma senza caricare l'embedder."""

    def __init__(self, rows: dict[str, tuple[str, dict]]) -> None:
        self.rows = rows  # id -> (testo, metadati)

    def get(self, ids=None, where=None, include=None):
        selected = [i for i, (_, meta) in self.rows.items() if (ids is None or i in ids) and (not where or all(meta.get(k) == v for k, v in where.items()))]
        return {"ids": selected, "documents": [self.rows[i][0] for i in selected], "metadatas": [self.rows[i][1] for i in selected]}

    def delete(self, ids) -> None:
        for i in ids:
            self.rows.pop(i, None)


def _write_bm25(path: Path, texts_by_id: dict[str, str]) -> None:
    ids, texts = list(texts_by_id), list(texts_by_id.values())
    with open(path, "wb") as f:
        pickle.dump({"bm25": BM25Okapi([t.split() for t in texts]), "chunk_ids": ids, "texts": texts}, f)


def _bm25_ids(path: Path) -> set[str]:
    with open(path, "rb") as f:
        return set(pickle.load(f)["chunk_ids"])


def _error_lookup_ids() -> set[str]:
    conn = get_connection(get_settings())
    try:
        return {row[0] for row in conn.execute("SELECT chunk_id FROM error_lookup")}
    finally:
        conn.close()


def test_remove_document_chunks_clears_every_store_of_that_document_only(monkeypatch) -> None:
    settings = get_settings()
    collection = FakeCollection(
        {
            "a-old": ("testo vecchio", {"doc_id": "printf"}),
            "err-e60": ("errore", {"doc_id": "printf"}),  # id senza il doc_id, come i codici errore
            "altro": ("altro manuale", {"doc_id": "altro"}),
        }
    )
    monkeypatch.setattr(indexing, "get_chroma_collection", lambda s=None: collection)
    bm25_path = Path(settings.chroma_persist_dir).parent / "bm25_index.pkl"
    _write_bm25(bm25_path, {"a-old": "testo vecchio", "err-e60": "errore", "altro": "altro manuale"})
    conn = get_connection(settings)
    record_error_lookup(conn, [("E60", "err-e60"), ("X1", "altro")])
    conn.close()

    removed = indexing.remove_document_chunks("printf", settings)

    assert removed == 2
    assert set(collection.rows) == {"altro"}
    assert _bm25_ids(bm25_path) == {"altro"}
    assert _error_lookup_ids() == {"altro"}


def test_reconcile_stores_drops_orphans_and_adds_missing_chunks(monkeypatch) -> None:
    settings = get_settings()
    collection = FakeCollection({"c1": ("primo testo", {}), "c2": ("secondo testo", {})})
    monkeypatch.setattr(indexing, "get_chroma_collection", lambda s=None: collection)
    bm25_path = Path(settings.chroma_persist_dir).parent / "bm25_index.pkl"
    _write_bm25(bm25_path, {"c1": "primo testo", "orfano": "vecchio testo"})  # manca c2, c'è un orfano
    conn = get_connection(settings)
    record_error_lookup(conn, [("E60", "c1"), ("E99", "orfano")])
    conn.close()

    report = indexing.reconcile_stores(settings)

    assert report == {"bm25_tolti": 1, "bm25_aggiunti": 1, "error_lookup_tolti": 1}
    assert _bm25_ids(bm25_path) == {"c1", "c2"}
    assert _error_lookup_ids() == {"c1"}


def test_prune_document_images_keeps_only_the_files_still_referenced() -> None:
    settings = get_settings()
    images = Path(settings.images_dir)
    images.mkdir(parents=True)
    for name in ("printf_p11_0.png", "printf_p11_1.png", "printf_p13_0.jpeg", "altro_p11_0.png", "note.txt"):
        (images / name).write_bytes(b"x")

    pruned = indexing.prune_document_images("printf", {str(images / "printf_p11_0.png")}, settings)

    assert pruned == 2
    assert sorted(f.name for f in images.iterdir()) == ["altro_p11_0.png", "note.txt", "printf_p11_0.png"]


def _rejected(page: int) -> KeySequenceResult:
    return KeySequenceResult(page=page, bbox=(0.0, 0.0, 1.0, 1.0), reconstructed_text="1 -> 2", source_lines=["1 2"], accepted=True)


def test_rejected_key_sequences_are_replaced_per_document_not_appended() -> None:
    settings = get_settings()
    out_path = Path(settings.images_dir).parent / "rejected_key_sequences.jsonl"

    _record_rejected_key_sequences("printf", "1", [_rejected(35), _rejected(37)], settings)
    _record_rejected_key_sequences("altro", "1", [_rejected(2)], settings)
    _record_rejected_key_sequences("printf", "1", [_rejected(41)], settings)  # nuova corsa: sostituisce le due di prima

    records = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert sorted((r["doc_id"], r["page"]) for r in records) == [("altro", 2), ("printf", 41)]

    _record_rejected_key_sequences("printf", "1", [], settings)  # tutto risolto: nessun record del documento resta
    records = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert [(r["doc_id"], r["page"]) for r in records] == [("altro", 2)]
