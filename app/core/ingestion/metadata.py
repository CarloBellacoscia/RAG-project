"""Metadati di documenti e chunk. Il `chunk_id` è deterministico (hash del percorso logico): reingerire lo stesso
documento produce gli stessi id.
"""
import hashlib
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel

# Pattern per riferimenti incrociati tipo "vedi cap. 3.10" o "vedi par. 4.2.1".
_RELATED_SECTION_RE = re.compile(
    r"vedi\s+(?:cap(?:itolo)?|par(?:agrafo)?)\.?\s*(\d{1,2}(?:\.\d{1,2}){0,3})",
    re.IGNORECASE,
)


class ChunkType(str, Enum):
    """Tipi di chunk: i quattro della specifica più `configuration` e `compliance` (contenuti citati dalla Challenge)."""

    PROCEDURE = "procedure"
    ERROR_CODE = "error_code"
    GLOSSARY = "glossary"
    GENERAL = "general"
    CONFIGURATION = "configuration"
    COMPLIANCE = "compliance"


class ImageRef(BaseModel):
    """Immagine associata a un chunk: `page` è l'indice PDF (da 0), `page_label` la pagina stampata, `description` la
    didascalia.
    """

    path: str
    bbox: tuple[float, float, float, float]
    page: int
    page_label: int | None = None
    description: str | None = None
    labels: list[str] = []  # testo delle caselle della figura: lo legge il modello, non è la didascalia
    kind: str = "figura"  # "figura" o "scontrino" (scontrino d'esempio ritagliato dalla pagina)


class ComplianceNote(BaseModel):
    """Avviso di conformità di una sezione: nota fiscale del documento o frase del manuale con la sua fonte."""

    kind: Literal["fiscale", "manuale"]
    text: str
    source_section: str | None = None
    source_page: int | None = None
    source_pdf_page: int | None = None


class ChunkMetadata(BaseModel):
    """Metadati di ogni chunk indicizzato. `page_start`/`page_end` sono indici PDF (da 0), `page_label_*` le pagine stampate."""

    chunk_id: str
    doc_id: str
    doc_version: str
    model_firmware: list[str] = []
    chunk_type: ChunkType
    section_path: str
    page_start: int
    page_end: int
    page_label_start: int
    page_label_end: int
    error_code: str | None = None
    related_sections: list[str] = []
    images: list[ImageRef] = []
    ocr_low_confidence: bool = False
    compliance_warning: str | None = None
    compliance_notes: list[ComplianceNote] = []
    ingested_at: datetime


def compute_content_hash(pdf_bytes: bytes) -> str:
    """Calcola l'hash SHA-256 del contenuto del PDF, usato per l'idempotenza."""
    return hashlib.sha256(pdf_bytes).hexdigest()


def compute_chunk_id(
    doc_id: str,
    doc_version: str,
    chunk_type: ChunkType,
    section_path: str,
    part_index: int,
) -> str:
    """Genera un chunk_id deterministico dal percorso logico del chunk."""
    key = f"{doc_id}|{doc_version}|{chunk_type.value}|{section_path}|{part_index}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def extract_related_sections(text: str) -> list[str]:
    """Estrae riferimenti incrociati del tipo "vedi cap./par. X.Y" dal testo."""
    return sorted(set(_RELATED_SECTION_RE.findall(text)))


def compliance_summary(notes: list[ComplianceNote]) -> str | None:
    """Gli avvisi di una sezione in una frase, per il campo `compliance_warning` dei metadati."""
    if not notes:
        return None
    return " · ".join(("Operazione fiscale: " if n.kind == "fiscale" else "") + n.text for n in notes)


def build_chunk_metadata(
    *,
    doc_id: str,
    doc_version: str,
    chunk_type: ChunkType,
    section_path: str,
    part_index: int,
    text: str,
    page_start: int,
    page_end: int,
    page_labels: dict[int, int] | None = None,
    model_firmware: list[str] | None = None,
    error_code: str | None = None,
    images: list[ImageRef] | None = None,
    ocr_low_confidence: bool = False,
    compliance_notes: list[ComplianceNote] | None = None,
) -> ChunkMetadata:
    """Metadati di un chunk; per le pagine senza numero stampato si usa la numerazione del visualizzatore (indice + 1)."""
    page_labels = page_labels or {}
    compliance_notes = compliance_notes or []
    return ChunkMetadata(
        chunk_id=compute_chunk_id(doc_id, doc_version, chunk_type, section_path, part_index),
        doc_id=doc_id,
        doc_version=doc_version,
        model_firmware=model_firmware or [],
        chunk_type=chunk_type,
        section_path=section_path,
        page_start=page_start,
        page_end=page_end,
        page_label_start=page_labels.get(page_start, page_start + 1),
        page_label_end=page_labels.get(page_end, page_end + 1),
        error_code=error_code,
        related_sections=extract_related_sections(text),
        images=images or [],
        ocr_low_confidence=ocr_low_confidence,
        compliance_warning=compliance_summary(compliance_notes),
        compliance_notes=compliance_notes,
        ingested_at=datetime.now(timezone.utc),
    )
