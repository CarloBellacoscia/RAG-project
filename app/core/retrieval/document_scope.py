"""Elenco dei manuali indicizzati e filtro morbido per modello/versione.

Se `model_filter` corrisponde a un manuale i risultati si restringono a quello, altrimenti la ricerca resta su tutti
e l'utente viene avvisato. Si usano solo i chunk della versione più recente di ogni documento.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import Settings, get_settings
from app.core.ingestion.db import get_connection
from app.core.ingestion.manifest import get_document_config
from app.core.retrieval.hybrid_retrieval import RetrievedChunk

_MIN_ALIAS_LENGTH = 3


@dataclass
class DocumentInfo:
    """Un manuale indicizzato, nella sua versione più recente."""

    doc_id: str
    doc_version: str
    file_name: str
    ingested_at: str
    edizione: str | None = None
    modelli: list[str] = field(default_factory=list)

    @property
    def aliases(self) -> list[str]:
        """Nomi con cui l'utente può indicare il manuale: id, nome del file e modelli di `documents.yaml`."""
        return [self.doc_id, Path(self.file_name).stem, *self.modelli]


def list_documents(settings: Settings | None = None) -> list[DocumentInfo]:
    """Manuali registrati dall'ingestione, uno per `doc_id` (la versione più recente), per nome."""
    settings = settings or get_settings()
    conn = get_connection(settings)
    try:
        rows = conn.execute(
            """
            SELECT doc_id, doc_version, file_name, ingested_at FROM documents
            WHERE file_name IS NOT NULL ORDER BY ingested_at DESC
            """
        ).fetchall()
    finally:
        conn.close()
    latest: dict[str, DocumentInfo] = {}
    for doc_id, doc_version, file_name, ingested_at in rows:
        if doc_id in latest:
            continue
        config = get_document_config(doc_id, settings)
        latest[doc_id] = DocumentInfo(
            doc_id=doc_id,
            doc_version=doc_version,
            file_name=file_name,
            ingested_at=ingested_at,
            edizione=config.edizione if config else None,
            modelli=list(config.modelli) if config else [],
        )
    return sorted(latest.values(), key=lambda d: d.doc_id)


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def resolve_model_filter(model_filter: str | None, settings: Settings | None = None) -> set[str]:
    """`doc_id` dei manuali che corrispondono a `model_filter`, senza punteggiatura né maiuscole; vuoto se nessuno."""
    wanted = _normalize(model_filter or "")
    if len(wanted) < _MIN_ALIAS_LENGTH:
        return set()
    matches = set()
    for document in list_documents(settings):
        for alias in map(_normalize, document.aliases):
            if len(alias) >= _MIN_ALIAS_LENGTH and (alias in wanted or wanted in alias):
                matches.add(document.doc_id)
                break
    return matches


def scope_results(
    results: list[RetrievedChunk], doc_ids: set[str] | None = None, settings: Settings | None = None
) -> list[RetrievedChunk]:
    """Restringe i risultati ai manuali scelti (`doc_ids`, se non vuoto) e alla versione più recente di ciascuno."""
    latest = {d.doc_id: d.doc_version for d in list_documents(settings)}

    def keep(chunk: RetrievedChunk) -> bool:
        doc_id = chunk.metadata.get("doc_id")
        if doc_ids and doc_id not in doc_ids:
            return False
        registered = latest.get(doc_id)
        return registered is None or chunk.metadata.get("doc_version", registered) == registered

    return [chunk for chunk in results if keep(chunk)]
