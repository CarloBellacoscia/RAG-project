"""Sequenze di tasti (riquadri vettoriali collegati da frecce) lette dal modello di visione locale.

L'estrazione del testo legge le parole dei riquadri per posizione, nell'ordine sbagliato. Qui si localizzano i gruppi
di piccoli rettangoli, li legge `qwen3-vl` e la lettura si accetta solo se le sue cifre coincidono con quelle del testo
nativo: un numero sbagliato in una procedura di cassa è pericoloso.
"""
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
import ollama
import structlog

from app.core.config import Settings, get_settings
from app.core.ingestion.parsing import PageContent

logger = structlog.get_logger(__name__)

# Dimensione di un singolo tasto: esclude linee sottilissime, bordi di pagina e tabelle intere
_MIN_BOX_SIDE_PT = 5.0
_MAX_BOX_SIDE_PT = 300.0
# Un diagramma ha sempre più di un paio di riquadri
_MIN_BOXES_PER_CANDIDATE = 3
# Distanza entro cui due riquadri sono dello stesso gruppo: unisce le righe di una sequenza (~8-10 pt),
# non la sequenza e il riquadro "A display:" che la segue (~23-36 pt)
_CLUSTER_MARGIN_PT = 8.0
# Margine del ritaglio, per non tagliare i riquadri estremi o le frecce
_RENDER_MARGIN_PT = 12.0

# Oltre queste dimensioni il gruppo è un "effetto catena" di pannelli decorativi, non un diagramma
_MAX_CANDIDATE_HEIGHT_PT = 200.0
_MAX_CANDIDATE_WIDTH_PT = 520.0

# Il modello di visione a volte risponde vuoto sullo stesso ritaglio: si riprova prima di scartare
_EMPTY_READ_RETRIES = 2

_PROMPT = (
    "Questa immagine mostra sequenze di tasti da premere su un registratore di cassa: "
    "riquadri con numeri o nomi di tasti, collegati da frecce che indicano l'ordine. "
    "Alcuni riquadri hanno testo su due righe (es. un'abbreviazione del nome tasto), "
    "trattali come un unico tasto. Trascrivi OGNI riga come sequenza separata da \" -> \", "
    "nell'ordine esatto indicato dalle frecce. Non aggiungere spiegazioni, solo le sequenze."
)

_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÿ0-9]+")


@dataclass
class KeySequenceCandidate:
    """Regione candidata: gruppo di piccoli rettangoli vettoriali vicini, non ancora letta."""

    page: int
    bbox: tuple[float, float, float, float]
    source_lines: list[str]


@dataclass
class KeySequenceResult:
    """Esito della lettura (tentata) di una `KeySequenceCandidate`."""

    page: int
    bbox: tuple[float, float, float, float]
    reconstructed_text: str
    source_lines: list[str]
    accepted: bool
    # Un risultato accettato può non essere applicato, se le sue righe sorgente non si ritrovano nel testo
    applied: bool = False


def _small_rects(page: fitz.Page) -> list[fitz.Rect]:
    """Rettangoli disegnati come tracciati vettoriali, nel range di dimensione di un tasto."""
    rects = []
    for drawing in page.get_drawings():
        rect = drawing["rect"]
        if rect.width <= 0 or rect.height <= 0:
            continue
        if rect.width < _MIN_BOX_SIDE_PT or rect.height < _MIN_BOX_SIDE_PT:
            continue
        if rect.width > _MAX_BOX_SIDE_PT or rect.height > _MAX_BOX_SIDE_PT:
            continue
        rects.append(rect)
    return rects


def _cluster_rects(rects: list[fitz.Rect], margin: float = _CLUSTER_MARGIN_PT) -> list[list[fitz.Rect]]:
    """Raggruppa i rettangoli vicini (union-find sulle bbox espanse): serve solo a trovare l'area da ritagliare."""
    n = len(rects)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    expanded = [fitz.Rect(r.x0 - margin, r.y0 - margin, r.x1 + margin, r.y1 + margin) for r in rects]
    for i in range(n):
        for j in range(i + 1, n):
            if expanded[i].intersects(expanded[j]):
                union(i, j)

    groups: dict[int, list[fitz.Rect]] = {}
    for i, r in enumerate(rects):
        groups.setdefault(find(i), []).append(r)
    return list(groups.values())


def find_key_sequence_candidates(
    pdf_path: Path, page_number: int, page: PageContent, settings: Settings | None = None
) -> list[KeySequenceCandidate]:
    """Gruppi di piccoli rettangoli vicini introdotti da "Digitare:", con le righe di testo native che coprono (da sostituire)."""
    settings = settings or get_settings()
    doc = fitz.open(pdf_path)
    try:
        fitz_page = doc[page_number]
        rects = _small_rects(fitz_page)
        groups = _cluster_rects(rects)

        # Una riga appartiene al gruppo se si sovrappone a un riquadro reale, non al solo inviluppo: altrimenti
        # il blocco "A display: ..." successivo verrebbe cancellato con la sequenza
        groups = [g for g in groups if len(g) >= _MIN_BOXES_PER_CANDIDATE]
        line_sets = [
            {
                i
                for i, line in enumerate(page.lines)
                if any(r.y0 - 3 <= (line.top + line.bottom) / 2 <= r.y1 + 3 for r in group)
            }
            for group in groups
        ]
        # Gruppi che condividono righe si fondono: una riga con un ampio spazio tra due tasti finiva in due gruppi
        # e la lettura parziale di uno sostituiva la riga intera
        merged: list[tuple[list[fitz.Rect], set[int]]] = [
            (list(group), set(lines_idx)) for group, lines_idx in zip(groups, line_sets) if lines_idx
        ]
        changed = True
        while changed:
            changed = False
            for i in range(len(merged)):
                for j in range(i + 1, len(merged)):
                    if merged[i][1] & merged[j][1]:
                        merged[i][0].extend(merged[j][0])
                        merged[i][1].update(merged[j][1])
                        del merged[j]
                        changed = True
                        break
                if changed:
                    break

        candidates = []
        for group, lines_idx in merged:
            x0 = min(r.x0 for r in group)
            y0 = min(r.y0 for r in group)
            x1 = max(r.x1 for r in group)
            y1 = max(r.y1 for r in group)
            if (y1 - y0) > _MAX_CANDIDATE_HEIGHT_PT or (x1 - x0) > _MAX_CANDIDATE_WIDTH_PT:
                continue
            source_lines = [page.lines[i].text for i in sorted(lines_idx)]
            # Filtro di contenuto: la geometria non distingue un diagramma da una didascalia, un display o uno scontrino.
            # In questo manuale ogni diagramma di tasti è introdotto da "Digitare:" (con i due punti: il verbo da solo
            # compare anche nella prosa). Non si generalizza ad altri manuali; senza, la regione resta com'è.
            nearby_above = [line.text for line in page.lines if y0 - 60 <= line.bottom <= y0 + 5]
            haystack = " ".join(source_lines + nearby_above).lower()
            if "digitare:" not in haystack:
                continue
            candidates.append(KeySequenceCandidate(page=page_number, bbox=(x0, y0, x1, y1), source_lines=source_lines))
        return candidates
    finally:
        doc.close()


def read_key_sequence(pdf_path: Path, candidate: KeySequenceCandidate, settings: Settings | None = None) -> str:
    """Ritaglia la candidata come immagine e la fa leggere al modello di visione (con `num_ctx` esplicito)."""
    settings = settings or get_settings()
    doc = fitz.open(pdf_path)
    try:
        fitz_page = doc[candidate.page]
        x0, y0, x1, y1 = candidate.bbox
        clip = fitz.Rect(x0 - _RENDER_MARGIN_PT, y0 - _RENDER_MARGIN_PT, x1 + _RENDER_MARGIN_PT, y1 + _RENDER_MARGIN_PT)
        pixmap = fitz_page.get_pixmap(clip=clip, dpi=300)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        pixmap.save(tmp_path)
    finally:
        doc.close()

    try:
        client = ollama.Client(host=settings.ollama_host)
        text = ""
        for attempt in range(1 + _EMPTY_READ_RETRIES):
            response = client.chat(
                model=settings.ollama_vision_model,
                messages=[{"role": "user", "content": _PROMPT, "images": [tmp_path]}],
                options={"num_ctx": settings.key_sequence_vl_num_ctx},
            )
            text = response["message"]["content"]
            if text.strip():
                break
            logger.warning("key_sequence_empty_read", page=candidate.page, attempt=attempt + 1)
        return text
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _passes_lexical_check(reconstructed_text: str, source_lines: list[str], threshold: float) -> bool:
    """Accetta la ricostruzione solo se le sue cifre coincidono con quelle del testo nativo (confronto a multiset).

    Non verifica l'ordine, che si affida al modello.
    """
    if not reconstructed_text.strip():
        return False
    source_numeric = Counter(t for t in _TOKEN_RE.findall(" ".join(source_lines)) if t.isdigit())
    recon_numeric = Counter(t for t in _TOKEN_RE.findall(reconstructed_text) if t.isdigit())
    if not recon_numeric and not source_numeric:
        return True
    # Precisione (nessuna cifra inventata) e completezza (la sostituzione cancella le righe sorgente)
    overlap = sum((recon_numeric & source_numeric).values())
    precision = overlap / sum(recon_numeric.values()) if recon_numeric else 0.0
    recall = overlap / sum(source_numeric.values()) if source_numeric else 1.0
    return precision >= threshold and recall >= threshold


def detect_key_sequences(
    pdf_path: Path, page_number: int, page: PageContent, settings: Settings | None = None
) -> list[KeySequenceResult]:
    """Localizza e legge le sequenze di una pagina; un errore del modello lascia la regione com'è e non blocca l'ingestione."""
    settings = settings or get_settings()
    if not settings.enable_key_sequence_detection:
        return []

    candidates = find_key_sequence_candidates(pdf_path, page_number, page, settings)
    results = []
    for candidate in candidates:
        try:
            reconstructed = read_key_sequence(pdf_path, candidate, settings)
        except Exception:
            logger.warning("key_sequence_read_failed", page=page_number, bbox=candidate.bbox, exc_info=True)
            results.append(
                KeySequenceResult(page=page_number, bbox=candidate.bbox, reconstructed_text="", source_lines=candidate.source_lines, accepted=False)
            )
            continue

        reconstructed = reconstructed.strip()
        accepted = _passes_lexical_check(reconstructed, candidate.source_lines, settings.key_sequence_lexical_match_threshold)
        results.append(
            KeySequenceResult(page=page_number, bbox=candidate.bbox, reconstructed_text=reconstructed, source_lines=candidate.source_lines, accepted=accepted)
        )
    return results


def _token_bag(lines: list[str]) -> Counter:
    return Counter(t.lower() for t in _TOKEN_RE.findall(" ".join(lines)))


def _find_source_window(lines: list[str], src: list[str]) -> tuple[int, int] | None:
    """Posizione `(inizio, lunghezza)` delle righe di testo che corrispondono a `src`: prima la sequenza esatta, poi una
    finestra di 1-2 righe in più o in meno con le stesse parole (cambia solo l'a capo).
    """
    n = len(src)
    for start in range(len(lines) - n + 1):
        if lines[start : start + n] == src:
            return start, n
    wanted = _token_bag(src)
    for size in sorted({max(1, n + d) for d in (0, -1, 1, -2, 2)}, key=lambda s: abs(s - n)):
        for start in range(len(lines) - size + 1):
            if _token_bag(lines[start : start + size]) == wanted:
                return start, size
    return None


def apply_key_sequence_substitutions(page_text: str, results: list[KeySequenceResult]) -> str:
    """Sostituisce le righe grezze con la ricostruzione accettata; se non le ritrova, la aggiunge senza cancellare nulla."""
    lines = page_text.splitlines()
    for result in results:
        if not result.accepted or not result.source_lines:
            continue
        found = _find_source_window(lines, result.source_lines)
        if found is None:
            # Righe non riconosciute come blocco: non si cancella nulla, la ricostruzione si aggiunge sotto la prima
            # riga sorgente ritrovata (il prefisso più lungo, almeno 3 parole).
            first = result.source_lines[0].split()
            anchor = next(
                (
                    i
                    for size in range(len(first), 2, -1)
                    for i, line in enumerate(lines)
                    if " ".join(first[:size]) in " ".join(line.split())
                ),
                None,
            )
            if anchor is None:
                logger.warning("key_sequence_substitution_no_match", page=result.page, bbox=result.bbox)
                continue
            lines.insert(anchor + 1, result.reconstructed_text)
            result.applied = True
            logger.info("key_sequence_appended_without_replacing", page=result.page, bbox=result.bbox)
            continue
        start, size = found
        replacement = result.reconstructed_text
        # "Digitare:" può stare sulla stessa riga della sequenza: non va cancellato
        if "digitare:" in " ".join(result.source_lines).lower() and "digitare:" not in replacement.lower():
            replacement = "Digitare:\n" + replacement
        lines[start : start + size] = [replacement]
        result.applied = True
    return "\n".join(lines)
