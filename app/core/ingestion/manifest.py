"""Configurazione per documento (`app/config/documents.yaml`) e avvisi di conformità per sezione.

Gli avvisi sono deterministici: la nota normativa per le sezioni fiscali e frasi copiate dal manuale, con la loro fonte.
"""
import re
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.ingestion.metadata import ComplianceNote

_SECTION_NUMBER_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*)(?=[\s.:–-]|$)")


class ManualNotice(BaseModel):
    """Una frase del manuale da mostrare come avviso quando la risposta cita `sezioni`."""

    sezioni: list[str]
    fonte: str
    testo: str


class ClarificationOption(BaseModel):
    """Una delle operazioni tra cui far scegliere: la domanda da proporre e le sue sezioni."""

    domanda: str
    sezioni: list[str]
    attivatori: list[str]


class SimilarOperations(BaseModel):
    """Operazioni diverse che l'operatore chiama spesso con le stesse parole (vedi `retrieval.clarification`)."""

    chiarimento: str
    precisano: list[str] = []
    opzioni: list[ClarificationOption]


class DocumentConfig(BaseModel):
    """Voce di `documents.yaml` per un documento."""

    file: str
    edizione: str | None = None
    modelli: list[str] = []
    nota_normativa: str | None = None
    sezioni_fiscali: list[str] = []
    avvisi: list[ManualNotice] = []
    operazioni_simili: list[SimilarOperations] = []


@lru_cache
def _load_manifest(path: str, mtime: float) -> dict[str, DocumentConfig]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return {doc_id: DocumentConfig.model_validate(entry) for doc_id, entry in raw.items()}


def get_document_config(doc_id: str, settings: Settings | None = None) -> DocumentConfig | None:
    """Configurazione del documento, o `None` se il file manca o non ha una voce per `doc_id`."""
    settings = settings or get_settings()
    path = Path(settings.documents_manifest_path)
    if not path.exists():
        return None
    return _load_manifest(str(path), path.stat().st_mtime).get(doc_id)


def section_number(section_path: str) -> str | None:
    """Numero iniziale di un titolo di sezione ("2.2.1 SOSTITUZIONE ..." -> "2.2.1")."""
    match = _SECTION_NUMBER_RE.match(section_path.strip())
    return match.group(1) if match else None


def in_sections(section_path: str, numbers: list[str]) -> bool:
    """Vero se la sezione è una di `numbers` o una loro sottosezione ("6" comprende "6.1", non "60")."""
    number = section_number(section_path)
    return number is not None and any(number == n or number.startswith(n + ".") for n in numbers)


def _normalize(text: str) -> str:
    return " ".join(text.split())


def build_compliance_notes(
    config: DocumentConfig | None,
    sections: list[tuple[str, str, int, int]],
) -> dict[str, list[ComplianceNote]]:
    """Avvisi di conformità per titolo di sezione.

    `sections`: (titolo, testo, pagina stampata, pagina PDF da 1). Solleva `ValueError` se il testo di un avviso non
    compare nella sezione indicata come fonte: un avviso è sempre una citazione del manuale.
    """
    if config is None:
        return {}
    by_number = {section_number(title): (title, text, page, pdf_page) for title, text, page, pdf_page in sections}

    sourced: list[tuple[ManualNotice, ComplianceNote]] = []
    for notice in config.avvisi:
        source = by_number.get(notice.fonte)
        if source is None or _normalize(notice.testo) not in _normalize(source[1]):
            raise ValueError(f"Avviso di documents.yaml non trovato nella sezione {notice.fonte}: {notice.testo!r}")
        title, _, page, pdf_page = source
        note = ComplianceNote(
            kind="manuale",
            text=_normalize(notice.testo),
            source_section=title,
            source_page=page,
            source_pdf_page=pdf_page,
        )
        sourced.append((notice, note))

    notes: dict[str, list[ComplianceNote]] = {}
    for title, *_ in sections:
        section_notes: list[ComplianceNote] = []
        if config.nota_normativa and in_sections(title, config.sezioni_fiscali):
            section_notes.append(ComplianceNote(kind="fiscale", text=_normalize(config.nota_normativa)))
        section_notes.extend(note for notice, note in sourced if in_sections(title, notice.sezioni))
        if section_notes:
            notes[title] = section_notes
    return notes
