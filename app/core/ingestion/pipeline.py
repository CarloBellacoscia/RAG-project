"""Pipeline di ingestione: parsing, OCR delle pagine scannerizzate, sequenze di tasti, chunking, indicizzazione."""
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import structlog

from app.core.config import Settings, get_settings
from app.core.ingestion.chunking import Chunk, chunk_document, detect_sections
from app.core.ingestion.db import get_connection, get_ingested_hash, record_ingestion
from app.core.ingestion.indexing import index_chunks, prune_document_images, reconcile_stores, remove_document_chunks
from app.core.ingestion.key_sequences import KeySequenceResult, apply_key_sequence_substitutions, detect_key_sequences
from app.core.ingestion.manifest import build_compliance_notes, get_document_config
from app.core.ingestion.metadata import compute_content_hash
from app.core.ingestion.ocr import ocr_page
from app.core.ingestion.parsing import (
    ParsedDocument,
    detect_boilerplate,
    detect_page_labels,
    extract_all_tables,
    extract_images,
    extract_pdf_pages,
    strip_boilerplate,
)

# Da incrementare quando cambia l'output dell'ingestione per lo stesso PDF: invalida l'hash registrato.
_PIPELINE_VERSION = "9"

logger = structlog.get_logger(__name__)


@dataclass
class IngestResult:
    """Esito di un'ingestion di documento."""

    doc_id: str
    doc_version: str
    skipped: bool
    chunks_created: int
    pages_ocr: int
    chunks_ocr_low_confidence: int
    rejected_key_sequences: int = 0


def _parse_with_ocr_fallback(
    pdf_path: Path, settings: Settings
) -> tuple[ParsedDocument, set[int], list[KeySequenceResult]]:
    """Pagine pulite (OCR per le scannerizzate, sequenze di tasti ricostruite), immagini e pagine stampate.

    Ritorna anche le sequenze non applicate (scartate dal controllo lessicale o senza righe da sostituire), che il
    chiamante salva per la revisione: non bloccano mai l'ingestione.
    """
    pages = extract_pdf_pages(pdf_path, settings)
    boilerplate = detect_boilerplate(pages, settings=settings)

    ocr_low_confidence_pages: set[int] = set()
    not_applied_key_sequences: list[KeySequenceResult] = []
    cleaned_pages = []
    for page in pages:
        text = page.text
        if page.is_scanned and not settings.ocr_enabled:
            text = ""
            ocr_low_confidence_pages.add(page.page_number)
        elif page.is_scanned:
            ocr_result = ocr_page(pdf_path, page.page_number, settings=settings)
            text = ocr_result.text
            if ocr_result.low_confidence:
                ocr_low_confidence_pages.add(page.page_number)
        text = strip_boilerplate(text, boilerplate)
        if not page.is_scanned:
            key_sequence_results = detect_key_sequences(pdf_path, page.page_number, page, settings)
            text = apply_key_sequence_substitutions(text, key_sequence_results)
            not_applied_key_sequences.extend(r for r in key_sequence_results if not r.applied)
        cleaned_pages.append(
            type(page)(
                page_number=page.page_number,
                text=text,
                words=page.words,
                width=page.width,
                height=page.height,
                char_density=page.char_density,
                is_scanned=page.is_scanned,
                lines=page.lines,
            )
        )

    images_by_page = {p.page_number: extract_images(pdf_path, p.page_number, settings, p.figures) for p in pages}
    parsed = ParsedDocument(
        pages=cleaned_pages,
        images_by_page=images_by_page,
        page_labels=detect_page_labels(pages, boilerplate, settings=settings),
    )
    return parsed, ocr_low_confidence_pages, not_applied_key_sequences


def ingest_document(
    pdf_path: Path,
    doc_id: str,
    doc_version: str,
    model_firmware: list[str] | None = None,
    settings: Settings | None = None,
) -> IngestResult:
    """Ingestione completa di un manuale, idempotente: se l'hash (PDF, versione della pipeline, voce di `documents.yaml`)
    non è cambiato non fa nulla. Altrimenti sostituisce per intero il documento negli indici.
    """
    settings = settings or get_settings()
    pdf_bytes = pdf_path.read_bytes()
    config = get_document_config(doc_id, settings)
    # Operazioni simili e nomi dei modelli servono solo alla ricerca: non cambiano l'indice.
    config_bytes = config.model_dump_json(exclude={"operazioni_simili", "modelli"}).encode() if config else b""
    content_hash = compute_content_hash(pdf_bytes + _PIPELINE_VERSION.encode() + config_bytes)

    conn = get_connection(settings)
    try:
        previous_hash = get_ingested_hash(conn, doc_id, doc_version)
        if previous_hash == content_hash:
            return IngestResult(
                doc_id=doc_id,
                doc_version=doc_version,
                skipped=True,
                chunks_created=0,
                pages_ocr=0,
                chunks_ocr_low_confidence=0,
            )

        parsed, ocr_low_confidence_pages, not_applied_key_sequences = _parse_with_ocr_fallback(pdf_path, settings)
        _record_rejected_key_sequences(doc_id, doc_version, not_applied_key_sequences, settings)
        sections = detect_sections(parsed.pages)
        labels = parsed.page_labels
        compliance_notes = build_compliance_notes(
            config,
            [(s.path, s.text, labels.get(s.page_start, s.page_start + 1), s.page_start + 1) for s in sections],
        )
        tables_by_page = extract_all_tables(pdf_path)
        chunks: list[Chunk] = chunk_document(
            doc_id=doc_id,
            doc_version=doc_version,
            sections=sections,
            model_firmware=model_firmware,
            ocr_low_confidence_pages=ocr_low_confidence_pages,
            tables_by_page=tables_by_page,
            images_by_page=parsed.images_by_page,
            images_dir=settings.images_dir,
            page_labels=labels,
            compliance_notes=compliance_notes,
            settings=settings,
        )

        # Sostituzione completa: i chunk che la nuova versione non produce più non restano nell'indice.
        removed = remove_document_chunks(doc_id, settings)
        index_chunks(chunks, settings)
        reconciled = reconcile_stores(settings)
        pruned_images = prune_document_images(
            doc_id, {img.path for c in chunks for img in c.metadata.images}, settings
        )
        logger.info(
            "ingestion_indexed",
            doc_id=doc_id,
            chunks=len(chunks),
            chunks_sostituiti=removed,
            immagini_tolte=pruned_images,
            **reconciled,
        )
        record_ingestion(conn, doc_id, doc_version, content_hash, datetime.now(timezone.utc).isoformat(), pdf_path)

        return IngestResult(
            doc_id=doc_id,
            doc_version=doc_version,
            skipped=False,
            chunks_created=len(chunks),
            pages_ocr=sum(1 for p in parsed.pages if p.is_scanned),
            chunks_ocr_low_confidence=sum(1 for c in chunks if c.metadata.ocr_low_confidence),
            rejected_key_sequences=len(not_applied_key_sequences),
        )
    finally:
        conn.close()


def _record_rejected_key_sequences(
    doc_id: str, doc_version: str, results: list[KeySequenceResult], settings: Settings
) -> None:
    """Salva le sequenze di tasti non applicate in `rejected_key_sequences.jsonl`, sostituendo i record dello stesso
    documento e versione.
    """
    out_path = Path(settings.images_dir).parent / "rejected_key_sequences.jsonl"
    kept: list[str] = []
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (record.get("doc_id"), record.get("doc_version")) != (doc_id, doc_version):
                kept.append(line)
    if not results and not kept and not out_path.exists():
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for line in kept:
            f.write(line + "\n")
        for result in results:
            f.write(
                json.dumps(
                    {
                        "doc_id": doc_id,
                        "doc_version": doc_version,
                        "page": result.page,
                        "bbox": list(result.bbox),
                        "accepted": result.accepted,
                        "source_lines": result.source_lines,
                        "reconstructed_text": result.reconstructed_text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
