"""Parsing dei manuali PDF: testo e coordinate (pdfplumber), tracciati e immagini (PyMuPDF), pannelli e figure."""
import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF
import pdfplumber

from app.core.config import Settings, get_settings


@dataclass
class PageLine:
    """Una riga di testo (parole raggruppate per coordinata verticale) con la dimensione media del font, per i titoli."""

    text: str
    avg_font_size: float
    top: float
    bottom: float
    x0: float
    x1: float


@dataclass
class FigureRegion:
    """Area di pagina da ritagliare come immagine (scontrino d'esempio o figura), con le etichette delle caselle e le
    aree di testo estraneo da coprire di bianco nel ritaglio.
    """

    bbox: tuple[float, float, float, float]
    kind: str = "figura"
    labels: list[str] = field(default_factory=list)
    masks: list[tuple[float, float, float, float]] = field(default_factory=list)  # testo estraneo da coprire nel ritaglio


@dataclass
class PageContent:
    """Testo e struttura estratti da una singola pagina del PDF."""

    page_number: int  # 0-based
    text: str
    words: list[dict]
    width: float
    height: float
    char_density: float
    is_scanned: bool
    lines: list[PageLine] = field(default_factory=list)
    figures: list[FigureRegion] = field(default_factory=list)


@dataclass
class ExtractedImage:
    """Un'immagine embedded estratta da una pagina, con bounding box."""

    page: int
    bbox: tuple[float, float, float, float]
    image_bytes: bytes
    ext: str
    labels: list[str] = field(default_factory=list)  # testo delle caselle della figura, una voce per casella
    kind: str = "figura"  # "figura" o "scontrino"


def _char_density(text: str, width: float, height: float) -> float:
    """Caratteri per cm^2 (le coordinate pdfplumber sono in punti, 72/pollice)."""
    area_cm2 = (width / 72 * 2.54) * (height / 72 * 2.54)
    if area_cm2 <= 0:
        return 0.0
    return len(text) / area_cm2


def is_scanned_page(char_density: float, settings: Settings | None = None) -> bool:
    """Determina se una pagina è probabilmente scannerizzata (poco testo estratto)."""
    settings = settings or get_settings()
    return char_density < settings.scanned_page_density_threshold


def _line_from_word_cluster(words: list[dict]) -> PageLine:
    words = sorted(words, key=lambda w: w["x0"])
    text = " ".join(w["text"] for w in words)
    sizes = [w.get("size", 0.0) for w in words]
    avg_size = sum(sizes) / len(sizes) if sizes else 0.0
    return PageLine(
        text=text,
        avg_font_size=avg_size,
        top=min(w["top"] for w in words),
        bottom=max(w["bottom"] for w in words),
        x0=min(w["x0"] for w in words),
        x1=max(w["x1"] for w in words),
    )


def cluster_words_into_lines(words: list[dict], top_tolerance: float = 2.0) -> list[PageLine]:
    """Raggruppa le parole (con `size`) in righe per coordinata verticale (`top`)."""
    if not words:
        return []
    words_sorted = sorted(words, key=lambda w: (round(w["top"], 1), w["x0"]))
    lines: list[PageLine] = []
    bucket: list[dict] = [words_sorted[0]]
    bucket_top = words_sorted[0]["top"]
    for w in words_sorted[1:]:
        if abs(w["top"] - bucket_top) <= top_tolerance:
            bucket.append(w)
        else:
            lines.append(_line_from_word_cluster(bucket))
            bucket = [w]
            bucket_top = w["top"]
    lines.append(_line_from_word_cluster(bucket))
    return lines


_CLEAR_ZONE_PT = 30.0  # larghezza del corridoio tra le colonne che nessuna parola deve attraversare
_MIN_BAND_ROWS = 6  # righe consecutive a corridoio libero per parlare di due colonne
_MIN_SIDE_ROWS = 3  # righe con testo a sinistra e a destra del corridoio nella stessa fascia
_FOOTER_HEADER_FRACTION = 0.07  # fascia alta/bassa della pagina ignorata (numero di pagina accanto al piè di pagina)


def _word_rows(words: list[dict], top_tolerance: float = 2.0) -> list[list[dict]]:
    """Parole raggruppate in righe per coordinata verticale, ordinate da sinistra a destra."""
    rows: list[list[dict]] = []
    row_top = 0.0
    for word in sorted(words, key=lambda w: (round(w["top"], 1), w["x0"])):
        if rows and abs(word["top"] - row_top) <= top_tolerance:
            rows[-1].append(word)
        else:
            rows.append([word])
            row_top = word["top"]
    return [sorted(row, key=lambda w: w["x0"]) for row in rows]


def _column_bands(rows: list[list[dict]], body: set[int], gutter: float) -> list[list[int]]:
    """Fasce di righe consecutive senza parole nel corridoio attorno a `gutter`, con testo da entrambi i lati."""
    half = _CLEAR_ZONE_PT / 2
    bands: list[list[int]] = []
    run: list[int] = []

    def close() -> None:
        left = sum(any((w["x0"] + w["x1"]) / 2 < gutter for w in rows[i]) for i in run)
        right = sum(any((w["x0"] + w["x1"]) / 2 >= gutter for w in rows[i]) for i in run)
        if len(run) >= _MIN_BAND_ROWS and left >= _MIN_SIDE_ROWS and right >= _MIN_SIDE_ROWS:
            bands.append(list(run))
        run.clear()

    for index, row in enumerate(rows):
        if index in body and not any(w["x1"] > gutter - half and w["x0"] < gutter + half for w in row):
            run.append(index)
        else:
            close()
    close()
    return bands


def reorder_columns(words: list[dict], page_width: float, page_height: float) -> str | None:
    """Testo della pagina con le due colonne di ogni fascia lette una dopo l'altra, o `None` se non ce ne sono.

    Una fascia è una serie di righe consecutive con un corridoio verticale libero e testo da entrambi i lati (un pannello
    accanto ai passi). Si scrive prima la colonna sinistra, poi la destra; i token della pagina non cambiano.
    """
    rows = _word_rows(words)
    if len(rows) < _MIN_BAND_ROWS:
        return None
    edge = page_height * _FOOTER_HEADER_FRACTION
    body = {
        i for i, r in enumerate(rows) if min(w["top"] for w in r) >= edge and max(w["bottom"] for w in r) <= page_height - edge
    }
    best: tuple[float, list[list[int]]] | None = None
    for gutter in range(int(page_width * 0.2), int(page_width * 0.8), 5):
        bands = _column_bands(rows, body, float(gutter))
        covered = sum(len(b) for b in bands)
        if covered and (best is None or covered > sum(len(b) for b in best[1])):
            best = (float(gutter), bands)
    if best is None:
        return None
    gutter, bands = best

    def text_of(group: list[dict]) -> list[str]:
        return [" ".join(w["text"] for w in row) for row in _word_rows(group)]

    in_band = {i: n for n, band in enumerate(bands) for i in band}
    out: list[str] = []
    done: set[int] = set()
    for index, row in enumerate(rows):
        n = in_band.get(index)
        if n is None:
            out.append(" ".join(w["text"] for w in row))
        elif n not in done:
            done.add(n)
            band_words = [w for i in bands[n] for w in rows[i]]
            out.extend(text_of([w for w in band_words if (w["x0"] + w["x1"]) / 2 < gutter]))
            out.extend(text_of([w for w in band_words if (w["x0"] + w["x1"]) / 2 >= gutter]))
    return "\n".join(out)


# --- Pannelli e figure: display, scontrini d'esempio, figure solo vettoriali --------------------------------------

_DISPLAY_FONTS = ("lucidaconsole", "digiface")  # ciò che mostra il display (cifre a 7 segmenti comprese)
_RECEIPT_FONTS = ("couriernew",)  # scontrino d'esempio
_PANEL_MIN_WIDTH_PT = 40.0
_PANEL_MAX_WIDTH_PT = 300.0
_PANEL_MIN_HEIGHT_PT = 20.0
_PANEL_MAX_HEIGHT_PT = 400.0
_DISPLAY_JOIN_GAP_PT = 4.0  # righe di display più vicine di così appartengono allo stesso riquadro
_PARAGRAPH_GAP_PT = 6.0  # spazio tra due righe di testo oltre il quale comincia un nuovo paragrafo
_STEP_MARKER_RE = re.compile(r"^(?:[A-Z]\)|\d{1,2}[.)])$")  # "A)", "B)", "1.", "2)"

# Una figura con indicazioni è un insieme di tracciati che si toccano (foto, caselle, frecce); un margine più largo
# fonderebbe figure vicine
_CONNECT_MARGIN_PT = 2.0
_RECEIPT_CONNECT_MARGIN_PT = 8.0  # la freccia verso lo scontrino finisce poco prima del suo bordo (5 pt a pag. 48)
_MAX_DRAWING_WIDTH_PT = 420.0  # i tracciati più larghi (cornici, righe di pagina) non fanno parte di una figura
_HEADER_BAND = 0.04  # frazione dell'altezza di pagina: sopra e sotto non ci sono figure
_FOOTER_BAND = 0.93
_CALLOUT_MIN_WIDTH_PT = 20.0
_CALLOUT_MIN_HEIGHT_PT = 10.0
_MAX_REGION_GROWTH = 2.5  # una casella collegata allo scontrino non può far crescere l'area oltre questo rapporto
_ARROW_MAX_GAP_PT = 10.0  # una freccia appartiene alla casella più vicina, se la sua estremità è entro questa distanza
_ROW_SPLIT_MIN_EXTENT_PT = 40.0  # le punte di una figura si dividono in «in alto»/«in basso» solo se sono su almeno tanto…
_ROW_SPLIT_MIN_GAP_PT = 30.0  # …e c'è un salto verticale di almeno tanto (stessa tolleranza per «la punta è sullo scontrino»)
_FIGURE_MIN_CELLS = 20  # figura solo vettoriale: almeno tante celle (rettangoli grandi come un tasto) collegate…
_FIGURE_MIN_COLUMNS = 4  # …disposte su almeno tante colonne (una tabella ne ha poche e molte righe)…
_FIGURE_MIN_WIDTH_PT = 150.0
_FIGURE_MIN_HEIGHT_PT = 100.0  # …su almeno questa area (la tastiera a 40 tasti di pag. 8: 87 celle, 11 colonne)
_CELL_MIN_SIDE_PT = 8.0
_CELL_MAX_WIDTH_PT = 130.0  # un tasto o una casella: più grande è lo sfondo della figura, non una cella
_CELL_MAX_HEIGHT_PT = 100.0
_CELL_ROW_TOLERANCE_PT = 15.0  # celle con il centro a questa distanza stanno nella stessa riga

Rect = tuple[float, float, float, float]


@dataclass
class Panel:
    """Un riquadro del manuale con il suo testo: `display`, `scontrino` d'esempio, `figura` vettoriale o `vista` (foto con
    caselle e frecce).

    `region`: area da ritagliare. Per lo scontrino `callouts` sono le caselle collegate e `callout_targets` la riga a cui
    punta ogni freccia; per la figura `cells` è il testo di ogni cella; per la vista `elements` sono le caselle con la
    punta della loro freccia.
    """

    kind: str
    words: list[dict]
    region: Rect | None = None
    callouts: list[str] = field(default_factory=list)
    callout_targets: list[str | None] = field(default_factory=list)
    callout_words: list[dict] = field(default_factory=list)
    cells: list[str] = field(default_factory=list)
    elements: list[tuple[str, tuple[float, float] | None]] = field(default_factory=list)
    figure_index: int = 1
    figure_total: int = 1

    @property
    def top(self) -> float:
        return min(w["top"] for w in self.words)

    @property
    def bottom(self) -> float:
        return max(w["bottom"] for w in self.words)

    @property
    def all_words(self) -> list[dict]:
        return [*self.words, *self.callout_words]

    def blocks(self) -> list[str]:
        """Il pannello come testo marcato: `[Display: …]` per riquadro, `[Scontrino d'esempio …]`, `[Figura: …]`."""
        if self.kind == "figura":
            return [f"[Figura: {' | '.join(self.cells)}]"]
        if self.kind == "vista":
            return [self._vista_block()]
        rows = _word_rows(self.words)
        lines = [" ".join(w["text"] for w in row) for row in rows]
        if self.kind == "scontrino":
            targets = [*self.callout_targets, *[None] * (len(self.callouts) - len(self.callout_targets))]
            return [
                f"[Scontrino d'esempio (immagine allegata): {' | '.join(lines)}]",
                *(
                    f"[Indicazione sullo scontrino: {callout}" + (f" → riga «{target}»]" if target else "]")
                    for callout, target in zip(self.callouts, targets)
                ),
            ]
        groups: list[list[str]] = []
        previous_bottom = 0.0
        for row, line in zip(rows, lines):
            if groups and min(w["top"] for w in row) - previous_bottom <= _DISPLAY_JOIN_GAP_PT:
                groups[-1].append(line)
            else:
                groups.append([line])
            previous_bottom = max(w["bottom"] for w in row)
        return [f"[Display: {' '.join(group)}]" for group in groups]


    def _rows_of_elements(self) -> list[list[str]]:
        """Le caselle con freccia in righe (alto/basso, se le punte stanno su altezze ben distinte), da sinistra a destra."""
        placed = sorted(((tip, label) for label, tip in self.elements if tip), key=lambda e: e[0][1])
        groups = [placed] if placed else []
        if len(placed) > 1 and placed[-1][0][1] - placed[0][0][1] >= _ROW_SPLIT_MIN_EXTENT_PT:
            gaps = [(placed[i + 1][0][1] - placed[i][0][1], i) for i in range(len(placed) - 1)]
            gap, at = max(gaps)
            if gap >= _ROW_SPLIT_MIN_GAP_PT:
                groups = [placed[: at + 1], placed[at + 1 :]]
        return [[label for _, label in sorted(group, key=lambda e: e[0][0])] for group in groups]

    def ordered_labels(self) -> list[str]:
        """Le etichette nell'ordine del blocco di testo: righe dall'alto, da sinistra a destra, poi quelle senza freccia."""
        return [label for row in self._rows_of_elements() for label in row] + [l for l, tip in self.elements if not tip]

    def _vista_block(self) -> str:
        """`[Figura 2 di 2 – elementi indicati dalle frecce. In alto, da sinistra a destra: …. Altri elementi: …]`."""
        name = "Figura" if self.figure_total == 1 else f"Figura {self.figure_index} di {self.figure_total}"
        head = f"{name} – elementi indicati dalle frecce"
        rows = self._rows_of_elements()
        zones = ("In alto", "In basso")
        if len(rows) == 1:
            parts = [f"{head}, da sinistra a destra: {'; '.join(rows[0])}"]
        else:
            parts = [head] + [f"{zone}, da sinistra a destra: {'; '.join(row)}" for zone, row in zip(zones, rows)]
        others = [label for label, tip in self.elements if not tip]
        if others:
            parts.append(f"Altri elementi: {'; '.join(others)}")
        return "[" + ". ".join(parts) + "]"


@dataclass(frozen=True)
class DrawnShape:
    """Un tracciato disegnato (riquadro, freccia…): rettangolo, punti dei segmenti, operazioni e se è pieno."""

    rect: Rect
    points: tuple[tuple[float, float], ...]
    ops: tuple[str, ...]
    filled: bool

    @property
    def is_box(self) -> bool:
        """Un riquadro: solo rettangoli, grandi come una casella (la sua sagoma piena non è una freccia)."""
        return (
            all(op == "re" for op in self.ops)
            and self.rect[2] - self.rect[0] >= _CALLOUT_MIN_WIDTH_PT
            and self.rect[3] - self.rect[1] >= _CALLOUT_MIN_HEIGHT_PT
        )


def drawn_shapes(drawings: Sequence[dict]) -> list[DrawnShape]:
    """`DrawnShape` dai tracciati di `fitz.Page.get_drawings()`: i punti servono a trovare la punta di una freccia."""
    shapes = []
    for drawing in drawings:
        points: list[tuple[float, float]] = []
        ops: list[str] = []
        for item in drawing["items"]:
            op = item[0]
            ops.append(op)
            if op == "l":
                points += [(item[1].x, item[1].y), (item[2].x, item[2].y)]
            elif op == "re":
                r = item[1]
                points += [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
            elif op == "c":
                points += [(item[1].x, item[1].y), (item[4].x, item[4].y)]
        r = drawing["rect"]
        shapes.append(DrawnShape((r.x0, r.y0, r.x1, r.y1), tuple(points), tuple(ops), drawing.get("fill") is not None))
    return shapes


def _distance_to_box(point: tuple[float, float], box: Rect) -> float:
    return math.hypot(max(box[0] - point[0], 0.0, point[0] - box[2]), max(box[1] - point[1], 0.0, point[1] - box[3]))


def arrow_tip(arrow: DrawnShape, box: Rect) -> tuple[float, float] | None:
    """Punta di una freccia che parte da `box`: dei due punti più distanti del tracciato, quello più lontano dalla casella."""
    points = arrow.points
    if len(points) < 2:
        return None
    a, b = max(((p, q) for i, p in enumerate(points) for q in points[i + 1 :]), key=lambda pq: math.dist(*pq))
    return a if _distance_to_box(a, box) >= _distance_to_box(b, box) else b


def arrow_tips(shapes: Sequence[DrawnShape], boxes: Sequence[Rect]) -> dict[Rect, tuple[float, float]]:
    """Per ogni casella la punta della freccia più vicina (ogni freccia va alla casella più vicina, entro 10 pt)."""
    arrows = [s for s in shapes if s.filled and not s.is_box and len(s.points) >= 2 and "c" not in s.ops]
    tips: dict[Rect, tuple[float, float]] = {}
    for arrow in arrows:
        gap, box = min(((min(_distance_to_box(p, b) for p in arrow.points), b) for b in boxes), default=(math.inf, None))
        if box is None or gap > _ARROW_MAX_GAP_PT:
            continue
        tip = arrow_tip(arrow, box)
        if tip is not None and (box not in tips or gap < min(_distance_to_box(p, box) for p in arrow.points)):
            tips.setdefault(box, tip)
    return tips


def _font_family(fontname: str) -> str | None:
    name = fontname.lower()
    if any(font in name for font in _DISPLAY_FONTS):
        return "display"
    if any(font in name for font in _RECEIPT_FONTS):
        return "scontrino"
    return None


def _bbox(word: dict) -> Rect:
    return (word["x0"], word["top"], word["x1"], word["bottom"])


def _area(rect: Rect) -> float:
    return max(rect[2] - rect[0], 0.0) * max(rect[3] - rect[1], 0.0)


def _union(a: Rect, b: Rect) -> Rect:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _inflate(rect: Rect, margin: float) -> Rect:
    return (rect[0] - margin, rect[1] - margin, rect[2] + margin, rect[3] + margin)


def _touch(a: Rect, b: Rect) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _center_inside(item: Rect, rect: Rect) -> bool:
    x, y = (item[0] + item[2]) / 2, (item[1] + item[3]) / 2
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


def _contains(outer: Rect, inner: Rect) -> bool:
    return outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]


def _same_rect(a: Rect, b: Rect, tolerance: float = 1.0) -> bool:
    return all(abs(x - y) <= tolerance for x, y in zip(a, b))


def usable_drawings(drawn_rects: Sequence[Rect], page_height: float) -> list[Rect]:
    """Tracciati che possono far parte di una figura: né cornici larghe né righe di intestazione e piè di pagina."""
    return [
        r
        for r in drawn_rects
        if r[2] - r[0] <= _MAX_DRAWING_WIDTH_PT and page_height * _HEADER_BAND < r[1] and r[3] < page_height * _FOOTER_BAND
    ]


def figure_region(
    drawings: Sequence[Rect], seed: Rect, margin: float = _CONNECT_MARGIN_PT
) -> tuple[Rect, list[Rect]]:
    """Area che unisce `seed` ai tracciati che lo toccano, a catena, e i tracciati usati (caselle e frecce fuori dalla foto)."""
    region, used, pending = seed, [], list(drawings)
    changed = True
    while changed:
        changed = False
        grown = _inflate(region, margin)
        for rect in list(pending):
            if _touch(grown, _inflate(rect, 0.5)):  # +0,5: una riga di larghezza zero ha comunque un'area
                region, grown = _union(region, rect), _inflate(_union(region, rect), margin)
                used.append(rect)
                pending.remove(rect)
                changed = True
    return region, used


def callout_rects(used: Sequence[Rect], seed: Rect) -> list[Rect]:
    """Caselle (non frecce, non la figura stessa né una cornice che la contiene) tra i tracciati collegati."""
    boxes: dict[tuple[int, ...], Rect] = {}
    for rect in used:
        if rect[2] - rect[0] >= _CALLOUT_MIN_WIDTH_PT and rect[3] - rect[1] >= _CALLOUT_MIN_HEIGHT_PT:
            if not _same_rect(rect, seed) and not _contains(rect, seed):
                boxes.setdefault(tuple(round(v) for v in rect), rect)
    return sorted(boxes.values(), key=lambda r: (round(r[1]), r[0]))


def find_panels(
    words: list[dict],
    chars: list[dict],
    drawn_rects: list[Rect],
    page_height: float = 842.0,
    shapes: Sequence[DrawnShape] = (),
) -> list[Panel]:
    """Riquadri disegnati che contengono testo in un font a larghezza fissa (display, scontrino), con le loro parole.

    Il riquadro è più affidabile di un corridoio tra le colonne. Una parola va al riquadro più piccolo che la contiene.
    Per lo scontrino si aggiungono le caselle collegate da una freccia, con la riga indicata, e la regione le comprende.
    """
    candidates = sorted(
        (
            r
            for r in drawn_rects
            if _PANEL_MIN_WIDTH_PT <= r[2] - r[0] <= _PANEL_MAX_WIDTH_PT
            and _PANEL_MIN_HEIGHT_PT <= r[3] - r[1] <= _PANEL_MAX_HEIGHT_PT
        ),
        key=_area,
    )
    drawings = usable_drawings(drawn_rects, page_height)

    def family(word: dict) -> str | None:
        """Famiglia a larghezza fissa dei caratteri di una parola, se ne ha almeno la metà (">12": il ">" è in Arial)."""
        fonts = Counter(
            _font_family(c.get("fontname", "")) for c in chars if c["text"].strip() and _center_inside(_bbox(c), _bbox(word))
        )
        total = sum(fonts.values())
        best = max(("display", "scontrino"), key=lambda f: fonts[f])
        return best if total and fonts[best] * 2 >= total else None

    panels: list[Panel] = []
    claimed: set[int] = set()
    for rect in candidates:
        families = {id(w): family(w) for w in words if id(w) not in claimed and _center_inside(_bbox(w), rect)}
        rect_words = [w for w in words if families.get(id(w))]
        if not rect_words:
            continue
        claimed.update(id(w) for w in rect_words)
        counts = Counter(families[id(w)] for w in rect_words)
        kind = "display" if counts["display"] >= counts["scontrino"] else "scontrino"
        panels.append(Panel(kind, rect_words, region=rect))

    for panel in panels:
        if panel.kind != "scontrino" or panel.region is None:
            continue
        region, used = figure_region(drawings, panel.region, _RECEIPT_CONNECT_MARGIN_PT)
        if _area(region) > _MAX_REGION_GROWTH * _area(panel.region):
            continue  # troppe cose collegate: non è una casella dello scontrino
        found: list[tuple[Rect, list[dict]]] = []
        for box in callout_rects(used, panel.region):
            box_words = [w for w in words if id(w) not in claimed and _center_inside(_bbox(w), box)]
            if box_words:
                claimed.update(id(w) for w in box_words)
                found.append((box, box_words))
        tips = arrow_tips(shapes, [box for box, _ in found])
        for box, box_words in found:
            panel.callout_words.extend(box_words)
            panel.callouts.append(" ".join(w["text"] for row in _word_rows(box_words) for w in row))
            panel.callout_targets.append(_receipt_row_at(panel, tips.get(box)))
        panel.region = region
    return sorted(panels, key=lambda p: p.top)


def _receipt_row_at(panel: Panel, tip: tuple[float, float] | None) -> str | None:
    """Riga dello scontrino più vicina in verticale alla punta della freccia, se la punta è sullo scontrino."""
    if tip is None or panel.region is None or not panel.words:
        return None
    left, right = min(w["x0"] for w in panel.words), max(w["x1"] for w in panel.words)
    if not left - _ROW_SPLIT_MIN_GAP_PT <= tip[0] <= right + _ROW_SPLIT_MIN_GAP_PT:
        return None
    rows = _word_rows(panel.words)
    row = min(rows, key=lambda r: abs((min(w["top"] for w in r) + max(w["bottom"] for w in r)) / 2 - tip[1]))
    return " ".join(w["text"] for w in row)


def find_raster_figures(
    words: list[dict],
    photos: Sequence[Rect],
    drawn_rects: list[Rect],
    shapes: Sequence[DrawnShape],
    page_height: float,
    taken: Sequence[Rect] = (),
) -> list[Panel]:
    """Foto con caselle di testo e frecce disegnate attorno, una per figura: gli elementi si elencano per la posizione
    della punta della freccia. Una foto senza caselle, o dentro un'area già presa, non è una vista.
    """
    drawings = usable_drawings(drawn_rects, page_height)
    claimed: set[int] = set()
    views: list[Panel] = []
    for photo in sorted(photos, key=lambda p: p[1]):
        if any(_contains(area, photo) for area in taken):
            continue
        region, used = figure_region(drawings, photo)
        found: list[tuple[Rect, list[dict]]] = []
        for box in callout_rects(used, photo):
            box_words = [w for w in words if id(w) not in claimed and _center_inside(_bbox(w), box)]
            if box_words:
                claimed.update(id(w) for w in box_words)
                found.append((box, box_words))
        if not found:
            continue
        tips = arrow_tips(shapes, [box for box, _ in found])
        elements = [
            (" ".join(w["text"] for row in _word_rows(box_words) for w in row).replace(";", ","), tips.get(box))
            for box, box_words in found
        ]
        views.append(Panel("vista", [w for _, box_words in found for w in box_words], region=region, elements=elements))
    for index, view in enumerate(views, start=1):
        view.figure_index, view.figure_total = index, len(views)
    return views


def find_vector_figures(
    words: list[dict], drawn_rects: list[Rect], page_height: float, taken: Sequence[Rect] = ()
) -> list[Panel]:
    """Figure fatte solo di tracciati (la tastiera a 40 tasti): molte celle su più colonne, testo letto cella per cella e
    per riga. Le tabelle hanno righe e filetti, non celle a griglia.
    """
    drawings = usable_drawings(drawn_rects, page_height)
    parent = list(range(len(drawings)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    inflated = [_inflate(r, _CONNECT_MARGIN_PT + 0.5) for r in drawings]
    for i in range(len(drawings)):
        for j in range(i + 1, len(drawings)):
            if _touch(inflated[i], inflated[j]):
                parent[find(i)] = find(j)
    groups: dict[int, list[Rect]] = {}
    for i, rect in enumerate(drawings):
        groups.setdefault(find(i), []).append(rect)

    figures: list[Panel] = []
    for group in groups.values():
        region = group[0]
        for rect in group[1:]:
            region = _union(region, rect)
        cells = [
            r
            for r in group
            if _CELL_MIN_SIDE_PT <= r[2] - r[0] <= _CELL_MAX_WIDTH_PT and _CELL_MIN_SIDE_PT <= r[3] - r[1] <= _CELL_MAX_HEIGHT_PT
        ]
        if (
            len(cells) < _FIGURE_MIN_CELLS
            or len({round(c[0] / 5) for c in cells}) < _FIGURE_MIN_COLUMNS
            or region[2] - region[0] < _FIGURE_MIN_WIDTH_PT
            or region[3] - region[1] < _FIGURE_MIN_HEIGHT_PT
            or any(_touch(region, other) for other in taken)
        ):
            continue
        inside = [w for w in words if _center_inside(_bbox(w), region)]
        if not inside:
            continue
        by_cell: dict[Rect, list[dict]] = {}
        for word in inside:
            holders = [c for c in cells if _center_inside(_bbox(word), c)]
            by_cell.setdefault(max(holders, key=_area) if holders else _bbox(word), []).append(word)
        ordered = sorted(by_cell, key=lambda c: (c[1] + c[3]) / 2)
        rows: list[list[Rect]] = []
        for cell in ordered:
            if rows and (cell[1] + cell[3]) / 2 - (rows[-1][0][1] + rows[-1][0][3]) / 2 <= _CELL_ROW_TOLERANCE_PT:
                rows[-1].append(cell)
            else:
                rows.append([cell])
        texts = [
            " ".join(w["text"] for row in _word_rows(by_cell[cell]) for w in row)
            for row in rows
            for cell in sorted(row, key=lambda c: c[0])
        ]
        figures.append(Panel("figura", inside, region=region, cells=texts))
    return figures


def _foreign_words(words: list[dict], panels: list[Panel], panel: Panel, margin: float = 4.0) -> list[Rect]:
    """Aree delle parole di nessun pannello che il ritaglio di `panel` sfiora (con il margine di rendering)."""
    if panel.region is None:
        return []
    claimed = {id(w) for other in panels for w in other.all_words}
    reach = _inflate(panel.region, margin)
    return [_bbox(w) for w in words if id(w) not in claimed and _touch(reach, _bbox(w))]


def compose_with_panels(words: list[dict], panels: list[Panel]) -> str:
    """Testo della pagina con ogni pannello fuori dal flusso, dopo il paragrafo con cui si sovrappone di più in verticale
    (o dopo l'ultimo sopra di sé): il testo di un passo non viene mai spezzato. I token della pagina non cambiano.
    """
    claimed = {id(w) for panel in panels for w in panel.all_words}
    rows = _word_rows([w for w in words if id(w) not in claimed])
    paragraphs: list[dict] = []
    previous_bottom = 0.0
    for row in rows:
        top, bottom = min(w["top"] for w in row), max(w["bottom"] for w in row)
        text = " ".join(w["text"] for w in row)
        starts_step = bool(_STEP_MARKER_RE.match(row[0]["text"]))
        if not paragraphs or starts_step or top - previous_bottom > _PARAGRAPH_GAP_PT:
            paragraphs.append({"top": top, "bottom": bottom, "lines": [text], "panels": []})
        else:
            paragraphs[-1]["lines"].append(text)
            paragraphs[-1]["bottom"] = max(paragraphs[-1]["bottom"], bottom)
        previous_bottom = bottom

    leading: list[Panel] = []  # pannelli sopra ogni paragrafo
    for panel in panels:
        overlaps = [
            (min(p["bottom"], panel.bottom) - max(p["top"], panel.top), i) for i, p in enumerate(paragraphs)
        ]
        best = max(overlaps, default=(0.0, -1))
        if best[0] > 0:
            paragraphs[best[1]]["panels"].append(panel)
            continue
        above = [i for i, p in enumerate(paragraphs) if p["bottom"] <= panel.top]
        if above:
            paragraphs[above[-1]]["panels"].append(panel)
        else:
            leading.append(panel)

    lines = [block for panel in leading for block in panel.blocks()]
    for paragraph in paragraphs:
        lines.extend(paragraph["lines"])
        lines.extend(block for panel in paragraph["panels"] for block in panel.blocks())
    return "\n".join(lines)


def extract_pdf_pages(pdf_path: Path, settings: Settings | None = None) -> list[PageContent]:
    """Estrae testo, parole (con font-size) e densità carattere per ogni pagina del PDF."""
    settings = settings or get_settings()
    pages: list[PageContent] = []
    with pdfplumber.open(pdf_path) as pdf, fitz.open(pdf_path) as drawn:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            words = page.extract_words(extra_attrs=["size"])
            shapes = drawn_shapes(drawn[i].get_drawings())
            rects = [shape.rect for shape in shapes]
            panels = find_panels(words, page.chars, rects, page.height, shapes)
            claimed = {id(w) for panel in panels for w in panel.all_words}
            panels += find_vector_figures(
                [w for w in words if id(w) not in claimed], rects, page.height, [p.region for p in panels if p.region]
            )
            claimed = {id(w) for panel in panels for w in panel.all_words}
            photos = []
            for image in drawn[i].get_images(full=True):
                for rect in drawn[i].get_image_rects(image[0])[:1]:
                    if rect.width >= settings.min_image_dimension_pt and rect.height >= settings.min_image_dimension_pt:
                        photos.append((rect.x0, rect.y0, rect.x1, rect.y1))
            panels += find_raster_figures(
                [w for w in words if id(w) not in claimed],
                photos,
                rects,
                shapes,
                page.height,
                [p.region for p in panels if p.region],
            )
            panels.sort(key=lambda panel: panel.top)
            body = words
            if panels:
                text = compose_with_panels(words, panels)
                claimed = {id(w) for panel in panels for w in panel.all_words}
                body = [w for w in words if id(w) not in claimed]  # righe coerenti con il testo (sequenze di tasti, titoli)
            else:
                text = reorder_columns(words, page.width, page.height) or text
            density = _char_density(text, page.width, page.height)
            pages.append(
                PageContent(
                    page_number=i,
                    text=text,
                    words=words,
                    width=page.width,
                    height=page.height,
                    char_density=density,
                    is_scanned=is_scanned_page(density, settings),
                    lines=cluster_words_into_lines(body),
                    figures=[
                        FigureRegion(
                            bbox=p.region,
                            kind="scontrino" if p.kind == "scontrino" else "figura",
                            labels=p.ordered_labels() if p.kind == "vista" else p.callouts,
                            masks=_foreign_words(words, panels, p),
                        )
                        for p in panels
                        if p.kind in ("scontrino", "figura", "vista") and p.region
                    ],
                )
            )
    return pages


_TRAILING_PAGE_NUMBER_RE = re.compile(r"\s*\d{1,4}\s*$")


def _normalize_boilerplate_line(line: str) -> str:
    """Toglie il numero di pagina finale prima dell'hash: alcuni footer finiscono con il numero ("...aggiornamenti. 3")."""
    return _TRAILING_PAGE_NUMBER_RE.sub("", line).strip()


def detect_boilerplate(
    pages: list[PageContent],
    top_n_lines: int | None = None,
    min_page_ratio: float | None = None,
    settings: Settings | None = None,
) -> set[str]:
    """Hash delle righe ricorrenti tra le prime/ultime `top_n_lines` di almeno `min_page_ratio` delle pagine."""
    settings = settings or get_settings()
    n = top_n_lines if top_n_lines is not None else settings.boilerplate_top_n_lines
    ratio = min_page_ratio if min_page_ratio is not None else settings.boilerplate_min_page_ratio

    counter: Counter[str] = Counter()
    for page in pages:
        lines = [line.strip() for line in page.text.splitlines() if line.strip()]
        candidate_lines = lines[:n] + lines[-n:]
        for line in candidate_lines:
            normalized = _normalize_boilerplate_line(line)
            if normalized:
                counter[hashlib.md5(normalized.encode("utf-8")).hexdigest()] += 1

    threshold = ratio * len(pages)
    return {h for h, count in counter.items() if count >= threshold}


def strip_boilerplate(text: str, boilerplate_hashes: set[str]) -> str:
    """Rimuove dal testo le righe il cui hash (a numero di pagina normalizzato) è boilerplate."""
    kept = [
        line
        for line in text.splitlines()
        if hashlib.md5(_normalize_boilerplate_line(line).encode("utf-8")).hexdigest() not in boilerplate_hashes
    ]
    return "\n".join(kept)


_PAGE_NUMBER_LINE_RE = re.compile(r"^\d{1,4}$")
_TRAILING_NUMBER_RE = re.compile(r"(\d{1,4})\s*$")


def detect_page_labels(
    pages: list[PageContent],
    boilerplate_hashes: set[str],
    top_n_lines: int | None = None,
    settings: Settings | None = None,
) -> dict[int, int]:
    """Numero di pagina stampato per indice di pagina (da 0).

    Si legge in fondo a un footer ricorrente o su una riga col solo numero; vince la differenza numero-indice più frequente,
    se almeno due pagine la condividono. Senza numerazione, o prima che cominci, si usa `indice + 1`.
    """
    settings = settings or get_settings()
    n = top_n_lines if top_n_lines is not None else settings.boilerplate_top_n_lines
    offsets_by_source: dict[str, Counter[int]] = {}
    for page in pages:
        lines = [line.strip() for line in page.text.splitlines() if line.strip()]
        seen_sources: set[str] = set()
        for line in lines[:n] + lines[-n:]:
            if _PAGE_NUMBER_LINE_RE.match(line):
                source, number = "riga_numero", int(line)
            elif (match := _TRAILING_NUMBER_RE.search(line)) and (
                source := hashlib.md5(_normalize_boilerplate_line(line).encode("utf-8")).hexdigest()
            ) in boilerplate_hashes:
                number = int(match.group(1))
            else:
                continue
            if source not in seen_sources:
                seen_sources.add(source)
                offsets_by_source.setdefault(source, Counter())[number - page.page_number] += 1

    best = max((c.most_common(1)[0] for c in offsets_by_source.values()), key=lambda oc: oc[1], default=None)
    offset = best[0] if best is not None and best[1] >= 2 else 1
    return {p.page_number: p.page_number + offset if p.page_number + offset >= 1 else p.page_number + 1 for p in pages}


def extract_all_tables(pdf_path: Path) -> dict[int, list[list[list[str | None]]]]:
    """Tabelle di ogni pagina con il rilevamento a linee di bordo di pdfplumber; senza bordi il chunking legge le righe."""
    tables_by_page: dict[int, list[list[list[str | None]]]] = {}
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            tables = page.extract_tables()
            if tables:
                tables_by_page[i] = tables
    return tables_by_page


def _render_region(
    page: fitz.Page,
    bbox: tuple[float, float, float, float],
    dpi: int = 170,
    margin: float = 4.0,
    masks: Sequence[Rect] = (),
) -> bytes:
    """PNG di una regione della pagina (testo, frecce e caselle comprese), con le `masks` coperte di bianco in memoria."""
    for mask in masks:
        page.draw_rect(fitz.Rect(*mask), color=None, fill=(1, 1, 1), overlay=True)
    clip = fitz.Rect(bbox[0] - margin, bbox[1] - margin, bbox[2] + margin, bbox[3] + margin) & page.rect
    zoom = dpi / 72
    return page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip, alpha=False).tobytes("png")


def extract_images(
    pdf_path: Path,
    page_number: int,
    settings: Settings | None = None,
    figures: Sequence[FigureRegion] = (),
) -> list[ExtractedImage]:
    """Immagini della pagina: i raster (esclusi i frammenti troppo piccoli e quelli dentro una figura) più i ritagli delle
    `figures`.
    """
    settings = settings or get_settings()
    doc = fitz.open(pdf_path)
    try:
        page = doc[page_number]
        images = []
        for img in page.get_images(full=True):
            xref = img[0]
            rects = page.get_image_rects(xref)
            if not rects:
                continue
            bbox = rects[0]
            if bbox.width < settings.min_image_dimension_pt or bbox.height < settings.min_image_dimension_pt:
                continue
            seed = (bbox.x0, bbox.y0, bbox.x1, bbox.y1)
            if any(_contains(figure.bbox, seed) for figure in figures):
                continue  # già dentro un ritaglio (il logo su uno scontrino d'esempio)
            base_image = doc.extract_image(xref)
            images.append(
                ExtractedImage(
                    page=page_number,
                    bbox=seed,
                    image_bytes=base_image["image"],
                    ext=base_image["ext"],
                )
            )
        for figure in figures:
            images.append(
                ExtractedImage(
                    page=page_number,
                    bbox=figure.bbox,
                    image_bytes=_render_region(page, figure.bbox, masks=figure.masks),
                    ext="png",
                    labels=list(figure.labels),
                    kind=figure.kind,
                )
            )
        return images
    finally:
        doc.close()


def save_extracted_image(image: ExtractedImage, out_path: Path) -> Path:
    """Salva su disco i byte di un'immagine già estratta (`extract_images`): un raster del PDF o un ritaglio di pagina."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(image.image_bytes)
    return out_path


@dataclass
class ParsedDocument:
    """Risultato del parsing di un documento: pagine pulite, immagini, numeri di pagina stampati."""

    pages: list[PageContent]
    images_by_page: dict[int, list[ExtractedImage]] = field(default_factory=dict)
    page_labels: dict[int, int] = field(default_factory=dict)
