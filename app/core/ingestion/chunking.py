"""Chunking strutturale (mai a finestra fissa): una procedura per sezione, un chunk per codice errore e per voce di
glossario, le sezioni generali divise per paragrafo oltre la soglia. I "token" delle soglie sono parole.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import Settings, get_settings
from app.core.ingestion.metadata import ChunkMetadata, ChunkType, ComplianceNote, ImageRef, build_chunk_metadata
from app.core.ingestion.parsing import ExtractedImage, PageContent, save_extracted_image

_HEADING_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\s+([A-ZÀ-Ü][^\n]{2,80})$")

# Riga di sommario: titolo, puntini, numero di pagina ("6.1 Chiusura fiscale giornaliera.......60")
_TOC_LINE_RE = re.compile(r"^.*\.{3,}\s*\d{1,4}\s*$")

# Passi numerati con la parentesi o con il punto: il manuale usa entrambi
_STEP_RE = re.compile(r"^\s*(?:[A-Z]\)|[A-Z]\.|\d{1,2}\)|\d{1,2}\.|Passo\s+\d{1,2})\s+\S", re.IGNORECASE)

_ERROR_LINE_RE = re.compile(r"^([A-Z]{1,3}-?\d{2,4})\s*[-:–]\s*(.+)$")
_ERROR_CODE_CELL_RE = re.compile(r"^([A-Z]{1,3}-?\d{2,4}|Warning)$")
# Codice errore ovunque nella cella (tabelle a colonna singola); "Warning" è una voce senza numero
_ERROR_CODE_TOKEN_RE = re.compile(r"\b([A-Z]{1,3}-?\d{2,4}|Warning)\b")
# Voce di glossario in prosa: "termine (note) : definizione", che prosegue fino alla voce successiva
_GLOSSARY_LINE_RE = re.compile(r"^([\wàèéìòùÀ-Ü][\wàèéìòùÀ-Ü()/\s]{0,49}?)\s*:\s*(.+)$")

_ERROR_SECTION_HINTS = ("errore", "messaggi di errore", "codici di errore")
_GLOSSARY_SECTION_HINTS = ("glossario",)

_SECTION_NUMBER_PREFIX_RE = re.compile(r"^\s*\d+(?:\.\d+)*\s+")
_FIGURE_REF_RE = re.compile(r"\(?\s*(?:vedi\s+)?fig\.?\s*\d+\s*\)?", re.IGNORECASE)

_CONFIGURATION_SECTION_HINTS = (
    "configurazion",
    "impostazion",
    "data e ora",
    "data/ora",
    "ora/data",
    "ora legale",
    "logo scontrino",
    "logo grafico",
    "collegamento pos",
    "connessione wifi",
    "connessione rete",
    "rete",
)
_COMPLIANCE_SECTION_HINTS = (
    "conformità",
    "conformita",
    "fiscalizzazion",
    "lotteria",
    "layout scontrino",
)


@dataclass
class Section:
    """Una sezione del manuale delimitata da un heading numerato."""

    path: str
    level: int
    page_start: int
    page_end: int
    text: str
    # Pagina (indice PDF) di ogni riga: una voce che prosegue sulla pagina successiva prende la pagina in cui inizia
    line_pages: list[int] = field(default_factory=list)

    def page_of_line(self, index: int) -> int:
        return self.line_pages[index] if index < len(self.line_pages) else self.page_start


@dataclass
class ErrorEntry:
    """Una voce della tabella dei codici errore."""

    code: str
    description: str
    page: int


@dataclass
class GlossaryEntry:
    """Una voce del glossario."""

    term: str
    definition: str
    page: int


@dataclass
class Chunk:
    """Un chunk pronto per l'indicizzazione: testo + metadati."""

    text: str
    metadata: ChunkMetadata


def word_count(text: str) -> int:
    """Approssima il numero di token come numero di parole (proxy offline)."""
    return len(text.split())


def _normalize_for_lookup(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _is_toc_page(page_text: str, min_ratio: float = 0.5) -> bool:
    """Pagina di sommario: la maggioranza delle righe ha puntini e numero di pagina (copre i titoli lunghi che vanno a capo)."""
    non_empty = [line.strip() for line in page_text.splitlines() if line.strip()]
    if not non_empty:
        return False
    toc_count = sum(1 for line in non_empty if _TOC_LINE_RE.match(line))
    return (toc_count / len(non_empty)) >= min_ratio


def detect_sections(pages: list[PageContent], font_size_ratio: float = 1.05) -> list[Section]:
    """Sezioni del documento dai titoli numerati.

    Si scartano le pagine e le righe di sommario e le righe con un corpo del testo normale (spec: font almeno 1,05 volte la
    media). Il testo prima del primo titolo finisce in "0 INTRODUZIONE", con le sue immagini.
    """
    all_sizes = [line.avg_font_size for page in pages for line in page.lines if line.avg_font_size > 0]
    baseline_size = sum(all_sizes) / len(all_sizes) if all_sizes else None

    sections: list[Section] = []
    current_path: str | None = "0 INTRODUZIONE"
    current_level = 1
    current_lines: list[str] = []
    current_line_pages: list[int] = []
    current_page_start = 0
    current_page_end = 0

    def flush() -> None:
        joined = "\n".join(current_lines)
        text = joined.strip()
        if current_path is not None and text:
            # `strip()` toglie le righe vuote iniziali: le pagine vanno allineate al testo che resta.
            skipped = joined[: len(joined) - len(joined.lstrip())].count("\n")
            sections.append(
                Section(
                    path=current_path,
                    level=current_level,
                    page_start=current_page_start,
                    page_end=current_page_end,
                    text=text,
                    line_pages=current_line_pages[skipped:],
                )
            )

    for page in pages:
        if _is_toc_page(page.text):
            continue
        size_by_line = {_normalize_for_lookup(l.text): l.avg_font_size for l in page.lines}
        for line in page.text.splitlines():
            stripped = line.strip()
            if _TOC_LINE_RE.match(stripped):
                continue

            match = _HEADING_RE.match(stripped)
            # Una sequenza di tasti letta come riga ("3 X 1 5 00 REPARTO 1") non è un titolo: i titoli veri hanno al
            # massimo un numero isolato ("1.5 TASTIERA 40 TASTI")
            if match and sum(token.isdigit() for token in match.group(2).split()) >= 2:
                match = None
            if match and baseline_size is not None:
                line_size = size_by_line.get(_normalize_for_lookup(stripped))
                if line_size is not None and line_size < baseline_size * font_size_ratio:
                    match = None

            if match:
                flush()
                number, title = match.groups()
                current_path = f"{number} {title}"
                current_level = number.count(".") + 1
                current_page_start = page.page_number
                current_page_end = page.page_number
                current_lines = []
                current_line_pages = []
            else:
                current_lines.append(line)
                current_line_pages.append(page.page_number)
                current_page_end = page.page_number
    flush()
    return sections


def is_step_procedure(text: str, min_steps: int = 2) -> bool:
    """Rileva se il testo contiene una sequenza di passi (A), B), 1), Passo N)."""
    step_lines = [line for line in text.splitlines() if _STEP_RE.match(line)]
    return len(step_lines) >= min_steps


def split_at_step_boundaries(text: str, max_tokens: int) -> list[str]:
    """Divide una procedura solo all'inizio di un passo, mai a metà di una sequenza; sotto `max_tokens` resta intera."""
    if word_count(text) <= max_tokens:
        return [text.strip()]

    lines = text.splitlines()
    step_start_indices = [i for i, line in enumerate(lines) if _STEP_RE.match(line)]
    if not step_start_indices:
        return [text.strip()]

    pieces: list[str] = []
    piece_lines: list[str] = []
    for i, line in enumerate(lines):
        is_new_step = i in step_start_indices
        if is_new_step and piece_lines and word_count("\n".join(piece_lines)) >= max_tokens:
            pieces.append("\n".join(piece_lines).strip())
            piece_lines = []
        piece_lines.append(line)
    if piece_lines:
        pieces.append("\n".join(piece_lines).strip())
    return [p for p in pieces if p]


def split_by_paragraph(text: str, max_tokens: int) -> list[str]:
    """Divide il testo per paragrafo (linea vuota), solo se supera `max_tokens`."""
    if word_count(text) <= max_tokens:
        return [text.strip()] if text.strip() else []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    current: list[str] = []
    for paragraph in paragraphs:
        current.append(paragraph)
        if word_count("\n\n".join(current)) >= max_tokens:
            pieces.append("\n\n".join(current))
            current = []
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def _table_rows_for_pages(
    tables_by_page: dict[int, list[list[list[str | None]]]] | None,
    page_start: int,
    page_end: int,
) -> list[tuple[int, list[str]]]:
    """Righe di tabella (celle non vuote, spazi normalizzati) nel range di pagine dato."""
    rows: list[tuple[int, list[str]]] = []
    if not tables_by_page:
        return rows
    for page_num in range(page_start, page_end + 1):
        for table in tables_by_page.get(page_num, []):
            for row in table:
                cells = [re.sub(r"\s+", " ", c).strip() for c in row if c and c.strip()]
                if cells:
                    rows.append((page_num, cells))
    return rows


def detect_error_codes(
    sections: list[Section],
    tables_by_page: dict[int, list[list[list[str | None]]]] | None = None,
) -> list[ErrorEntry]:
    """Voci di codice errore delle sezioni di errori: dalle tabelle (cella col codice, o codice dentro una cella unica),
    altrimenti dalle righe "CODICE: descrizione".
    """
    entries: list[ErrorEntry] = []
    for section in sections:
        if not any(hint in section.path.lower() for hint in _ERROR_SECTION_HINTS):
            continue

        found_in_table = False
        for page_num, cells in _table_rows_for_pages(tables_by_page, section.page_start, section.page_end):
            code_cell = next((c for c in cells if _ERROR_CODE_CELL_RE.match(c)), None)
            if code_cell:
                description = " ".join(c for c in cells if c != code_cell)
                if description:
                    entries.append(ErrorEntry(code=code_cell, description=description, page=page_num))
                    found_in_table = True
                continue

            blob = " ".join(cells)
            token_match = _ERROR_CODE_TOKEN_RE.search(blob)
            if token_match:
                code = token_match.group(1)
                description = re.sub(
                    r"\s+", " ", blob[: token_match.start()] + " " + blob[token_match.end() :]
                ).strip()
                if description:
                    entries.append(ErrorEntry(code=code, description=description, page=page_num))
                    found_in_table = True
        if found_in_table:
            continue

        for index, line in enumerate(section.text.splitlines()):
            match = _ERROR_LINE_RE.match(line.strip())
            if match:
                code, description = match.groups()
                entries.append(ErrorEntry(code=code, description=description, page=section.page_of_line(index)))
    return entries


def detect_glossary_entries(
    sections: list[Section],
    tables_by_page: dict[int, list[list[list[str | None]]]] | None = None,
) -> list[GlossaryEntry]:
    """Voci delle sezioni di glossario: dalle tabelle, altrimenti dalla prosa "termine : definizione"."""
    entries: list[GlossaryEntry] = []
    for section in sections:
        if not any(hint in section.path.lower() for hint in _GLOSSARY_SECTION_HINTS):
            continue

        found_in_table = False
        for page_num, cells in _table_rows_for_pages(tables_by_page, section.page_start, section.page_end):
            if len(cells) >= 2 and len(cells[0]) <= 40:
                term, *rest = cells
                definition = " ".join(rest)
                if definition:
                    entries.append(GlossaryEntry(term=term, definition=definition, page=page_num))
                    found_in_table = True
        if found_in_table:
            continue

        current_term: str | None = None
        current_def_parts: list[str] = []
        current_page = section.page_start

        def flush_current() -> None:
            if current_term is not None:
                definition = " ".join(current_def_parts).strip()
                if definition:
                    entries.append(GlossaryEntry(term=current_term.strip(), definition=definition, page=current_page))

        for index, line in enumerate(section.text.splitlines()):
            stripped = line.strip()
            if not stripped:
                continue
            match = _GLOSSARY_LINE_RE.match(stripped)
            if match:
                flush_current()
                current_term, first_part = match.groups()
                current_def_parts = [first_part]
                current_page = section.page_of_line(index)
            elif current_term is not None:
                current_def_parts.append(stripped)
        flush_current()
    return entries


def _figure_captions(text: str) -> list[str]:
    """Righe che citano una figura ("(Fig.1)"), in ordine di comparsa: didascalie candidate."""
    return [line.strip() for line in text.splitlines() if _FIGURE_REF_RE.search(line)]


def _build_image_refs(
    doc_id: str,
    section: Section,
    piece_text: str,
    images_by_page: dict[int, list[ExtractedImage]] | None,
    images_dir: Path | None,
    page_labels: dict[int, int] | None = None,
) -> list[ImageRef]:
    """Le immagini delle pagine della sezione, con una didascalia breve.

    Didascalia: la riga che cita "(Fig.N)", altrimenti "Figura – titolo" ("Scontrino d'esempio – titolo"), senza numeri
    perché il modello la ricopiava. Le etichette delle caselle restano in `labels` e le legge solo il modello. Con
    `images_dir` i file si scrivono su disco, altrimenti si calcolano solo percorso e didascalia.
    """
    if not images_by_page:
        return []

    fig_captions = _figure_captions(piece_text)
    fig_idx = 0
    refs: list[ImageRef] = []
    for page_num in range(section.page_start, section.page_end + 1):
        images = images_by_page.get(page_num, [])
        page_label = (page_labels or {}).get(page_num, page_num + 1)

        for idx, image in enumerate(images):
            ext = image.ext or "png"
            filename = f"{doc_id}_p{page_num}_{idx}.{ext}"
            path = (images_dir / filename) if images_dir else Path(filename)
            if images_dir:
                save_extracted_image(image, path)

            title = _SECTION_NUMBER_PREFIX_RE.sub("", section.path)
            if image.kind == "scontrino":
                description = f"Scontrino d'esempio – {title}"
            elif fig_idx < len(fig_captions):
                description = fig_captions[fig_idx]
                fig_idx += 1
            else:
                description = f"Figura – {title}"

            refs.append(
                ImageRef(
                    path=str(path),
                    bbox=image.bbox,
                    page=page_num,
                    page_label=page_label,
                    description=description,
                    labels=list(image.labels),
                    kind=image.kind,
                )
            )
    return refs


def chunk_document(
    doc_id: str,
    doc_version: str,
    sections: list[Section],
    model_firmware: list[str] | None = None,
    ocr_low_confidence_pages: set[int] | None = None,
    tables_by_page: dict[int, list[list[list[str | None]]]] | None = None,
    images_by_page: dict[int, list[ExtractedImage]] | None = None,
    images_dir: Path | str | None = None,
    page_labels: dict[int, int] | None = None,
    compliance_notes: dict[str, list[ComplianceNote]] | None = None,
    settings: Settings | None = None,
) -> list[Chunk]:
    """Divide le sezioni in chunk tipizzati con i loro metadati.

    Tipo di sezione: `compliance` > `configuration` > `procedure` (se ha una sequenza di passi) > `general`; errori e
    glossario hanno chunk propri. Tabelle, immagini, pagine stampate e avvisi sono facoltativi.
    """
    settings = settings or get_settings()
    ocr_low_confidence_pages = ocr_low_confidence_pages or set()
    compliance_notes = compliance_notes or {}
    images_dir_path = Path(images_dir) if images_dir else None

    error_entries = detect_error_codes(sections, tables_by_page)
    glossary_entries = detect_glossary_entries(sections, tables_by_page)
    error_section_paths = {s.path for s in sections if any(h in s.path.lower() for h in _ERROR_SECTION_HINTS)}
    glossary_section_paths = {s.path for s in sections if any(h in s.path.lower() for h in _GLOSSARY_SECTION_HINTS)}

    chunks: list[Chunk] = []

    for section in sections:
        if section.path in error_section_paths or section.path in glossary_section_paths:
            continue
        if not section.text.strip():
            continue

        path_lower = section.path.lower()
        is_procedure = is_step_procedure(section.text)
        if any(h in path_lower for h in _COMPLIANCE_SECTION_HINTS):
            chunk_type = ChunkType.COMPLIANCE
        elif any(h in path_lower for h in _CONFIGURATION_SECTION_HINTS):
            chunk_type = ChunkType.CONFIGURATION
        elif is_procedure:
            chunk_type = ChunkType.PROCEDURE
        else:
            chunk_type = ChunkType.GENERAL

        # Le sequenze di passi non si spezzano mai, nemmeno nelle sezioni di configurazione
        use_step_split = is_procedure and chunk_type in (ChunkType.PROCEDURE, ChunkType.CONFIGURATION)
        pieces = (
            split_at_step_boundaries(section.text, settings.chunk_max_tokens_procedure)
            if use_step_split
            else split_by_paragraph(section.text, settings.chunk_max_tokens_general)
        )
        low_conf = any(p in ocr_low_confidence_pages for p in range(section.page_start, section.page_end + 1))

        for part_index, piece in enumerate(pieces):
            images = _build_image_refs(
                doc_id, section, piece, images_by_page, images_dir_path, page_labels
            )
            metadata = build_chunk_metadata(
                doc_id=doc_id,
                doc_version=doc_version,
                chunk_type=chunk_type,
                section_path=section.path,
                part_index=part_index,
                text=piece,
                page_start=section.page_start,
                page_end=section.page_end,
                page_labels=page_labels,
                model_firmware=model_firmware,
                ocr_low_confidence=low_conf,
                images=images,
                compliance_notes=compliance_notes.get(section.path),
            )
            chunks.append(Chunk(text=piece, metadata=metadata))

    for error in error_entries:
        text = f"{error.code}: {error.description}"
        metadata = build_chunk_metadata(
            doc_id=doc_id,
            doc_version=doc_version,
            chunk_type=ChunkType.ERROR_CODE,
            section_path=next(iter(error_section_paths), "errori"),
            part_index=0,
            text=text,
            page_start=error.page,
            page_end=error.page,
            page_labels=page_labels,
            model_firmware=model_firmware,
            error_code=error.code,
            ocr_low_confidence=error.page in ocr_low_confidence_pages,
        )
        # Id leggibile e univoco per codice
        metadata = metadata.model_copy(update={"chunk_id": f"err-{error.code.lower()}"})
        chunks.append(Chunk(text=text, metadata=metadata))

    for term_entry in glossary_entries:
        text = f"{term_entry.term}: {term_entry.definition}"
        metadata = build_chunk_metadata(
            doc_id=doc_id,
            doc_version=doc_version,
            chunk_type=ChunkType.GLOSSARY,
            section_path=next(iter(glossary_section_paths), "glossario"),
            part_index=0,
            text=text,
            page_start=term_entry.page,
            page_end=term_entry.page,
            page_labels=page_labels,
            model_firmware=model_firmware,
            ocr_low_confidence=term_entry.page in ocr_low_confidence_pages,
        )
        metadata = metadata.model_copy(
            update={"chunk_id": f"gls-{re.sub(r'[^a-z0-9]+', '-', term_entry.term.lower()).strip('-')}"}
        )
        chunks.append(Chunk(text=text, metadata=metadata))

    return chunks
