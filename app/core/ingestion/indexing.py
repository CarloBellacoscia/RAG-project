"""Scrittura dei chunk su ChromaDB (denso), BM25 (sparso, serializzato con pickle) e SQLite (lookup errori)."""
import json
import pickle
import re
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

from app.core.config import Settings, get_settings
from app.core.ingestion.chunking import Chunk
from app.core.ingestion.db import get_connection, record_error_lookup

_COLLECTION_NAME = "manuali_cassa"
_BM25_FILENAME = "bm25_index.pkl"


def tokenize_it(text: str) -> list[str]:
    """Tokenizzazione dell'indice sparso; la usa anche il retrieval per la domanda, quindi deve restare identica."""
    return re.findall(r"[a-zàèéìòù0-9]+", text.lower())


@lru_cache
def _cached_chroma_collection(chroma_persist_dir: str, embedding_model: str):
    """Client Chroma ed embedder costruiti una sola volta per processo (l'embedder ricaricava i pesi a ogni chiamata)."""
    client = chromadb.PersistentClient(path=chroma_persist_dir)
    embedder = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embedding_model)
    return client.get_or_create_collection(
        name=_COLLECTION_NAME,
        embedding_function=embedder,
        metadata={"hnsw:space": "cosine"},
    )


def get_chroma_collection(settings: Settings | None = None):
    """Apre (creando se necessario, una sola volta per processo) la collection ChromaDB."""
    settings = settings or get_settings()
    return _cached_chroma_collection(settings.chroma_persist_dir, settings.embedding_model)


def _serialize_images(chunk: Chunk) -> str:
    """Le immagini del chunk in JSON per i metadati Chroma; `image_id` (nome del file) è l'id che il modello cita."""
    return json.dumps(
        [
            {
                "image_id": Path(img.path).stem,
                "path": img.path,
                "bbox": list(img.bbox),
                "page": img.page,
                "page_label": img.page_label,
                "description": img.description,
                "labels": img.labels,
                "kind": img.kind,
            }
            for img in chunk.metadata.images
        ]
    )


def index_chunks_dense(chunks: list[Chunk], settings: Settings | None = None) -> None:
    """Scrive (upsert) i chunk sulla collection ChromaDB, idempotente per chunk_id."""
    if not chunks:
        return
    collection = get_chroma_collection(settings)
    collection.upsert(
        ids=[c.metadata.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[
            {
                "doc_id": c.metadata.doc_id,
                "doc_version": c.metadata.doc_version,
                "chunk_type": c.metadata.chunk_type.value,
                "section_path": c.metadata.section_path,
                "page_start": c.metadata.page_start,
                "page_end": c.metadata.page_end,
                "page_label_start": c.metadata.page_label_start,
                "page_label_end": c.metadata.page_label_end,
                "error_code": c.metadata.error_code or "",
                "ocr_low_confidence": c.metadata.ocr_low_confidence,
                "compliance_warning": c.metadata.compliance_warning or "",
                "compliance_json": json.dumps([n.model_dump() for n in c.metadata.compliance_notes]),
                "images_json": _serialize_images(c),
            }
            for c in chunks
        ],
    )


def index_chunks_sparse(chunks: list[Chunk], settings: Settings | None = None) -> None:
    """Unisce i chunk al corpus BM25 su disco (per chunk_id) e ricostruisce l'indice, che non è incrementale."""
    settings = settings or get_settings()
    if not chunks:
        return

    out_path = Path(settings.chroma_persist_dir).parent / _BM25_FILENAME
    corpus: dict[str, str] = {}
    if out_path.exists():
        with open(out_path, "rb") as f:
            existing = pickle.load(f)
        corpus = dict(zip(existing["chunk_ids"], existing["texts"]))

    for c in chunks:
        corpus[c.metadata.chunk_id] = c.text

    chunk_ids = list(corpus.keys())
    texts = list(corpus.values())
    tokenized_corpus = [tokenize_it(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump({"bm25": bm25, "chunk_ids": chunk_ids, "texts": texts}, f)


def index_error_lookup(chunks: list[Chunk], settings: Settings | None = None) -> None:
    """Popola la tabella SQLite error_lookup(code, chunk_id) per i chunk di tipo error_code."""
    entries = [(c.metadata.error_code, c.metadata.chunk_id) for c in chunks if c.metadata.error_code]
    if not entries:
        return
    conn = get_connection(settings)
    try:
        record_error_lookup(conn, entries)
    finally:
        conn.close()


def remove_document_chunks(doc_id: str, settings: Settings | None = None) -> int:
    """Cancella da Chroma, BM25 ed `error_lookup` i chunk di `doc_id`; ritorna quanti.

    Un documento si reindicizza per intero: un upsert lascerebbe i chunk che la nuova ingestione non produce più.
    """
    settings = settings or get_settings()
    collection = get_chroma_collection(settings)
    old_ids = collection.get(where={"doc_id": doc_id}, include=[])["ids"]
    if not old_ids:
        return 0
    collection.delete(ids=old_ids)

    bm25_path = Path(settings.chroma_persist_dir).parent / _BM25_FILENAME
    if bm25_path.exists():
        with open(bm25_path, "rb") as f:
            existing = pickle.load(f)
        gone = set(old_ids)
        kept = [(i, t) for i, t in zip(existing["chunk_ids"], existing["texts"]) if i not in gone]
        if not kept:
            bm25_path.unlink()
        else:
            chunk_ids, texts = (list(x) for x in zip(*kept))
            with open(bm25_path, "wb") as f:
                pickle.dump({"bm25": BM25Okapi([tokenize_it(t) for t in texts]), "chunk_ids": chunk_ids, "texts": texts}, f)

    conn = get_connection(settings)
    try:
        conn.executemany("DELETE FROM error_lookup WHERE chunk_id = ?", [(i,) for i in old_ids])
        conn.commit()
    finally:
        conn.close()
    return len(old_ids)


def reconcile_stores(settings: Settings | None = None) -> dict[str, int]:
    """Riallinea BM25 ed `error_lookup` a Chroma, la fonte di verità; ritorna quante voci ha tolto o aggiunto."""
    settings = settings or get_settings()
    got = get_chroma_collection(settings).get(include=["documents"])
    ids, texts = list(got["ids"]), list(got["documents"])
    report = {"bm25_tolti": 0, "bm25_aggiunti": 0, "error_lookup_tolti": 0}

    bm25_path = Path(settings.chroma_persist_dir).parent / _BM25_FILENAME
    previous: set[str] = set()
    if bm25_path.exists():
        with open(bm25_path, "rb") as f:
            previous = set(pickle.load(f)["chunk_ids"])
    report["bm25_tolti"] = len(previous - set(ids))
    report["bm25_aggiunti"] = len(set(ids) - previous)
    if not ids:
        bm25_path.unlink(missing_ok=True)
    elif previous != set(ids):
        with open(bm25_path, "wb") as f:
            pickle.dump({"bm25": BM25Okapi([tokenize_it(t) for t in texts]), "chunk_ids": ids, "texts": texts}, f)

    conn = get_connection(settings)
    try:
        stale = [row[0] for row in conn.execute("SELECT DISTINCT chunk_id FROM error_lookup") if row[0] not in set(ids)]
        conn.executemany("DELETE FROM error_lookup WHERE chunk_id = ?", [(i,) for i in stale])
        conn.commit()
        report["error_lookup_tolti"] = len(stale)
    finally:
        conn.close()
    return report


def prune_document_images(doc_id: str, kept_paths: set[str], settings: Settings | None = None) -> int:
    """Cancella i file immagine di `doc_id` (`{doc_id}_p{pagina}_{n}.ext`) non usati dai chunk appena indicizzati."""
    settings = settings or get_settings()
    images_dir = Path(settings.images_dir)
    if not images_dir.is_dir():
        return 0
    pattern = re.compile(rf"^{re.escape(doc_id)}_p\d+_\d+\.\w+$")
    kept = {Path(p).name for p in kept_paths}
    stale = [f for f in images_dir.iterdir() if f.is_file() and pattern.match(f.name) and f.name not in kept]
    for f in stale:
        f.unlink()
    return len(stale)


def index_chunks(chunks: list[Chunk], settings: Settings | None = None) -> None:
    """Scrive i chunk su tutti gli store: denso (Chroma), sparso (BM25), lookup errori (SQLite)."""
    settings = settings or get_settings()
    index_chunks_dense(chunks, settings)
    index_chunks_sparse(chunks, settings)
    index_error_lookup(chunks, settings)
