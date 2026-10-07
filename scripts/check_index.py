"""Controlla che gli store dell'indice siano coerenti tra loro e, con `--fix`, toglie la spazzatura.

Controlli (in sola lettura, senza `--fix`):
  - chunk in Chroma per documento, e quanti non hanno il numero di pagina stampato (indice vecchio);
  - id in BM25 che non esistono più in Chroma, e chunk di Chroma assenti da BM25;
  - righe di `error_lookup` che puntano a chunk che non esistono;
  - file immagine del documento non referenziati da nessun chunk;
  - record per documento in `rejected_key_sequences.jsonl`.

Con `--fix`: riallinea BM25 ed `error_lookup` a Chroma e cancella i file immagine non referenziati.
Usa l'indice dell'applicazione (variabili `CHROMA_PERSIST_DIR`, `SQLITE_DB_PATH`, `IMAGES_DIR`) oppure
`--index-dir` per un indice di valutazione (es. `eval/.index`).

Uso: python scripts/check_index.py [--index-dir eval/.index] [--doc-id printf] [--fix]
"""
import argparse
import json
import os
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index-dir", type=Path, default=None, help="indice di valutazione (default: quello dell'app)")
    parser.add_argument("--doc-id", default="printf")
    parser.add_argument("--fix", action="store_true")
    args = parser.parse_args()
    if args.index_dir:
        index_dir = args.index_dir.resolve()
        os.environ["CHROMA_PERSIST_DIR"] = str(index_dir / "chroma")
        os.environ["SQLITE_DB_PATH"] = str(index_dir / "index.db")
        os.environ["IMAGES_DIR"] = str(index_dir / "images")

    from app.core.config import get_settings
    from app.core.ingestion.db import get_connection
    from app.core.ingestion.indexing import get_chroma_collection, prune_document_images, reconcile_stores

    settings = get_settings()
    got = get_chroma_collection(settings).get(include=["metadatas"])
    ids = set(got["ids"])
    print(f"Chroma: {len(ids)} chunk, per documento {dict(Counter(m.get('doc_id') for m in got['metadatas']))}")
    no_label = sum(1 for m in got["metadatas"] if not m.get("page_label_start"))
    print(f"  senza pagina stampata (indice costruito prima delle etichette): {no_label}")

    bm25_path = Path(settings.chroma_persist_dir).parent / "bm25_index.pkl"
    if bm25_path.exists():
        with open(bm25_path, "rb") as f:
            bm25_ids = set(pickle.load(f)["chunk_ids"])
        print(f"BM25: {len(bm25_ids)} id; non in Chroma {len(bm25_ids - ids)}; chunk di Chroma assenti {len(ids - bm25_ids)}")
    else:
        print("BM25: file assente")

    conn = get_connection(settings)
    try:
        lookup_ids = {row[0] for row in conn.execute("SELECT chunk_id FROM error_lookup")}
        documents = conn.execute("SELECT doc_id, doc_version, content_hash, ingested_at FROM documents").fetchall()
    finally:
        conn.close()
    print(f"error_lookup: {len(lookup_ids)} chunk; orfani {len(lookup_ids - ids)}")
    for doc_id, doc_version, content_hash, ingested_at in documents:
        print(f"documents: {doc_id} v{doc_version} hash {content_hash[:10]} indicizzato {ingested_at}")

    images_dir = Path(settings.images_dir)
    referenced = {
        Path(img["path"]).name
        for m in got["metadatas"]
        for img in json.loads(m.get("images_json") or "[]")
    }
    pattern = re.compile(rf"^{re.escape(args.doc_id)}_p\d+_\d+\.\w+$")
    files = [f.name for f in images_dir.iterdir() if f.is_file() and pattern.match(f.name)] if images_dir.is_dir() else []
    print(f"immagini: {len(files)} file di {args.doc_id}, {len(referenced)} referenziate, non referenziate {len(set(files) - referenced)}")

    rejected = Path(settings.images_dir).parent / "rejected_key_sequences.jsonl"
    if rejected.exists():
        records = [json.loads(line) for line in rejected.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"sequenze scartate: {dict(Counter((r['doc_id'], r['doc_version']) for r in records))}")

    if args.fix:
        print("--fix:", reconcile_stores(settings), "immagini tolte:", prune_document_images(args.doc_id, {str(images_dir / n) for n in referenced}, settings))


if __name__ == "__main__":
    main()
