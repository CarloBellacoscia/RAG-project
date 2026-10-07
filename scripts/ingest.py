"""Indicizza il manuale nell'indice dell'applicazione (`app/data`), sostituendo per intero quello precedente.

Serve dopo una modifica al codice di ingestion (la versione della pipeline è nell'hash: cambia e il
documento viene reindicizzato) o se l'indice è stato costruito prima di una modifica ai metadati,
per esempio le pagine stampate. I chunk vecchi del documento vengono cancellati da Chroma, BM25 ed
`error_lookup` prima di scrivere i nuovi.

Uso: python scripts/ingest.py [--pdf app/data/printf-manuale.pdf] [--doc-id printf] [--doc-version 1] [--force]
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdf", type=Path, default=REPO_ROOT / "app" / "data" / "printf-manuale.pdf")
    parser.add_argument("--doc-id", default="printf")
    parser.add_argument("--doc-version", default="1")
    parser.add_argument("--force", action="store_true", help="reindicizza anche se l'hash è invariato")
    args = parser.parse_args()

    from app.core.config import get_settings
    from app.core.ingestion.db import get_connection
    from app.core.ingestion.pipeline import ingest_document

    settings = get_settings()
    if args.force:
        conn = get_connection(settings)
        try:
            conn.execute("DELETE FROM documents WHERE doc_id = ? AND doc_version = ?", (args.doc_id, args.doc_version))
            conn.commit()
        finally:
            conn.close()
    result = ingest_document(args.pdf, doc_id=args.doc_id, doc_version=args.doc_version, settings=settings)
    if result.skipped:
        print("Indice già aggiornato (hash invariato): usa --force per reindicizzare.")
    else:
        print(
            f"Indicizzati {result.chunks_created} chunk; pagine OCR {result.pages_ocr}; "
            f"sequenze di tasti non applicate {result.rejected_key_sequences}."
        )


if __name__ == "__main__":
    main()
