"""Figure con caselle e frecce, scontrini d'esempio con la loro casella, figure solo vettoriali, copia dello scontrino."""
from pathlib import Path

import fitz

from app.core.generation.ollama_client import RECEIPT_REFERENCE, clean_text, strip_receipt_copy
from app.core.config import get_settings
from app.core.generation.prompt import format_chunks
from app.core.generation.rag_pipeline import _receipt_images
from app.core.generation.schema import ImageReference
from app.core.ingestion.parsing import (
    DrawnShape,
    FigureRegion,
    Panel,
    _word_rows,
    arrow_tip,
    arrow_tips,
    callout_rects,
    extract_images,
    figure_region,
    find_panels,
    find_raster_figures,
    find_vector_figures,
    usable_drawings,
)
from app.core.retrieval.hybrid_retrieval import RetrievedChunk


def _word(text: str, x0: float, x1: float, top: float, font: str = "Arial") -> dict:
    return {"text": text, "x0": x0, "x1": x1, "top": top, "bottom": top + 10, "fontname": font}


# --- regione di una figura ---------------------------------------------------------------------------------------


def test_region_joins_the_callout_box_and_the_arrow_that_touch_the_photo() -> None:
    photo = (134.0, 137.0, 461.0, 398.0)
    box = (110.0, 82.0, 390.0, 110.0)  # casella sopra la foto
    arrow = (280.0, 110.0, 281.0, 190.0)  # dalla casella dentro la foto
    far_box = (110.0, 430.0, 300.0, 460.0)  # casella di un'altra figura, a 30 pt

    region, used = figure_region([box, arrow, far_box], photo)

    assert region == (110.0, 82.0, 461.0, 398.0)
    assert far_box not in used and box in used and arrow in used


def test_region_does_not_chain_two_figures_a_few_points_apart() -> None:
    upper_photo = (134.0, 137.0, 461.0, 398.0)
    upper_box = (45.0, 391.0, 230.0, 414.0)
    lower_box = (130.0, 421.0, 280.0, 443.0)  # 7 pt sotto: appartiene alla figura sotto

    region, used = figure_region([upper_box, lower_box], upper_photo)

    assert lower_box not in used and region[3] == 414.0


def test_usable_drawings_leave_out_footer_rules_and_full_width_frames() -> None:
    footer_rule = (55.0, 794.0, 522.0, 794.0)
    frame = (20.0, 100.0, 570.0, 700.0)
    box = (100.0, 200.0, 200.0, 230.0)

    assert usable_drawings([footer_rule, frame, box], 842.0) == [box]


def test_callout_rects_skip_the_figure_arrows_and_duplicates() -> None:
    seed = (134.0, 137.0, 461.0, 398.0)
    box = (110.0, 82.0, 390.0, 110.0)
    arrow = (280.0, 110.0, 281.0, 190.0)

    assert callout_rects([box, box, arrow, seed], seed) == [box]


# --- ritaglio di un raster con casella e freccia (PDF generato) -------------------------------------------------


def _pdf_with_callout(path: Path, with_callout: bool = True) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 40, 40), False)
    pixmap.set_rect(pixmap.irect, (200, 200, 200))
    page.insert_image(fitz.Rect(150, 200, 350, 400), pixmap=pixmap)
    if with_callout:
        page.draw_rect(fitz.Rect(150, 120, 350, 150), color=(0, 0, 0))
        page.insert_textbox(fitz.Rect(155, 125, 345, 148), "USCITA SCONTRINO", fontsize=11)
        page.draw_line(fitz.Point(250, 150), fitz.Point(250, 260), color=(0, 0, 0))  # tocca casella e foto
    doc.save(path)
    doc.close()
    return path


def test_raster_keeps_its_original_bytes_unless_it_is_inside_a_figure(tmp_path: Path) -> None:
    pdf = _pdf_with_callout(tmp_path / "foto.pdf")

    [alone] = extract_images(pdf, 0)
    figure = FigureRegion(bbox=(150.0, 120.0, 350.0, 400.0), kind="figura", labels=["USCITA SCONTRINO"])
    inside = extract_images(pdf, 0, figures=[figure])

    assert alone.bbox == (150.0, 200.0, 350.0, 400.0) and alone.labels == []
    assert [image.kind for image in inside] == ["figura"]  # il raster dentro la figura non è un'immagine a parte
    assert inside[0].image_bytes.startswith(b"\x89PNG") and inside[0].labels == ["USCITA SCONTRINO"]


def test_figure_regions_become_crops_of_their_own_kind(tmp_path: Path) -> None:
    pdf = _pdf_with_callout(tmp_path / "scontrino.pdf", with_callout=False)
    region = FigureRegion(bbox=(100.0, 100.0, 300.0, 300.0), kind="scontrino", labels=["STAMPA CODICE FISCALE"])

    images = extract_images(pdf, 0, figures=[region])

    receipt = images[-1]
    assert receipt.kind == "scontrino" and receipt.labels == ["STAMPA CODICE FISCALE"]
    assert receipt.image_bytes.startswith(b"\x89PNG") and receipt.bbox == (100.0, 100.0, 300.0, 300.0)


# --- scontrino con la sua casella (pag. 48) ----------------------------------------------------------------------


def _receipt_page():
    receipt_rect = (75.0, 377.0, 228.0, 602.0)
    words = [_word("RAGIONE", 110, 160, 385, "CourierNew,Bold"), _word("SOCIALE", 165, 210, 385, "CourierNew,Bold")]
    words += [_word("C.F.", 80, 100, 566, "CourierNew"), _word("01033470251", 120, 200, 566, "CourierNew")]
    callout_box = (267.0, 529.0, 375.0, 558.0)
    words += [_word("STAMPA", 290, 330, 532), _word("CODICE", 285, 320, 544), _word("FISCALE", 325, 365, 544)]
    arrow = (233.0, 537.0, 266.0, 540.0)
    return words, [receipt_rect, callout_box, arrow]


def test_receipt_takes_the_callout_box_linked_by_the_arrow_and_the_region_includes_it() -> None:
    words, rects = _receipt_page()

    [panel] = find_panels(words, words, rects, 842.0)

    assert panel.kind == "scontrino"
    assert panel.callouts == ["STAMPA CODICE FISCALE"]
    assert panel.region == (75.0, 377.0, 375.0, 602.0)
    assert panel.blocks() == [
        "[Scontrino d'esempio (immagine allegata): RAGIONE SOCIALE | C.F. 01033470251]",
        "[Indicazione sullo scontrino: STAMPA CODICE FISCALE]",
    ]
    assert {w["text"] for w in panel.callout_words} == {"STAMPA", "CODICE", "FISCALE"}


def test_a_box_that_would_make_the_receipt_region_huge_is_not_a_callout() -> None:
    words, rects = _receipt_page()
    rects.append((228.0, 377.0, 420.0, 800.0 * 0.9))  # grande casella attaccata allo scontrino

    [panel] = find_panels(words, words, rects, 842.0)

    assert panel.callouts == [] and panel.region == (75.0, 377.0, 228.0, 602.0)


# --- figura solo vettoriale (tastiera di pag. 8) ------------------------------------------------------------------


def _keyboard():
    """Griglia di tasti 3x4 (45x45 pt) con sottocella per le lettere, dentro uno sfondo troppo grande per essere una cella."""
    words, rects = [], [(100.0, 130.0, 400.0, 380.0)]  # sfondo
    keys = [["CL", "X /ORA", "SHIFT"], ["7", "8", "9"], ["4", "5", "6"], ["1", "2", "3"]]
    for r, row in enumerate(keys):
        for c, label in enumerate(row):
            x0, y0 = 110.0 + c * 50, 140.0 + r * 50
            rects.append((x0, y0, x0 + 45, y0 + 45))
            rects.append((x0 + 5, y0 + 30, x0 + 40, y0 + 42))  # sottocella dentro il tasto
            words.append(_word(label, x0 + 8, x0 + 30, y0 + 8))
    words.append(_word("ABC", 165, 185, 190 + 32))  # lettere del tasto "8", nella sottocella
    return words, rects


def test_vector_figure_is_read_by_cells_and_rows() -> None:
    words, rects = _keyboard()
    rects += [(500.0 + i * 3, 600.0, 502.0 + i * 3, 604.0) for i in range(5)]  # pochi tracciati altrove: non una figura

    [figure] = find_vector_figures(words, rects, 842.0)

    assert figure.kind == "figura"
    assert figure.cells[:3] == ["CL", "X /ORA", "SHIFT"]
    assert "8 ABC" in figure.cells  # la sottocella con le lettere resta nel suo tasto
    assert figure.blocks()[0].startswith("[Figura: CL | X /ORA | SHIFT | 7 |")


def test_few_drawings_are_not_a_vector_figure() -> None:
    words = [_word("A", 110, 120, 140)]
    rects = [(100.0 + i * 50, 140.0, 140.0 + i * 50, 185.0) for i in range(5)]

    assert find_vector_figures(words, rects, 842.0) == []


# --- lo scontrino non si ricopia nei passi ------------------------------------------------------------------------


def test_copied_receipt_becomes_a_reference_and_the_sentence_survives() -> None:
    copied = (
        "Dopo la sequenza premere [CONTANTI]. Lo scontrino emesso sarà composto da: RAGIONE SOCIALE | UBICAZIONE | "
        "INDIRIZZO | REPARTO 05 20,00 | NR.0010 11/02/12 12:35 | MF U1 72000001. Il tasto [STORNO] esce dalla programmazione."
    )

    cleaned = strip_receipt_copy(copied)

    assert cleaned == (
        f"Dopo la sequenza premere [CONTANTI]. Lo scontrino emesso sarà composto da: {RECEIPT_REFERENCE}. "
        "Il tasto [STORNO] esce dalla programmazione."
    )
    assert "|" not in cleaned and "RAGIONE" not in cleaned


def test_marker_copy_and_plain_text_are_handled() -> None:
    assert strip_receipt_copy("Vedi [Scontrino d'esempio (immagine allegata): A | B | C | D]") == f"Vedi {RECEIPT_REFERENCE}"
    plain = "Premere [CONTANTI] | oppure [STORNO] per uscire."
    assert strip_receipt_copy(plain) == plain  # una sola barra: non è uno scontrino
    assert clean_text(f"1. {plain}") == plain


def _chunk(chunk_id: str, images: list[dict]) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, text="t", metadata={"doc_id": "printf", "images": images}, score=0.9)


def test_receipt_images_of_the_cited_chunks_are_attached() -> None:
    chunk = _chunk(
        "c1",
        [
            {"image_id": "printf_p44_0", "kind": "figura"},
            {"image_id": "printf_p44_1", "kind": "scontrino"},
        ],
    )
    pool = {
        i: ImageReference(image_id=i, document="m.pdf", page=44, bbox=(0, 0, 1, 1))
        for i in ("printf_p44_0", "printf_p44_1")
    }

    assert [img.image_id for img in _receipt_images([chunk], pool)] == ["printf_p44_1"]


def test_prompt_lists_the_callout_labels_next_to_the_short_caption() -> None:
    chunk = _chunk(
        "c1",
        [{"image_id": "printf_p6_0", "description": "Figura a p.6 – 1.3 VISTE", "labels": ["USCITA SCONTRINO", "VANO MMC"]}],
    )

    prompt = format_chunks([chunk])

    assert "printf_p6_0: Figura a p.6 – 1.3 VISTE (indica: USCITA SCONTRINO; VANO MMC)" in prompt


def test_word_rows_helper_still_orders_words_left_to_right() -> None:
    assert [[w["text"] for w in row] for row in _word_rows([_word("b", 50, 60, 10), _word("a", 10, 20, 10)])] == [["a", "b"]]


def test_words_the_crop_only_grazes_are_covered_in_white(tmp_path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect(fitz.Rect(100, 100, 300, 300), color=(0, 0, 0))
    page.insert_text((105, 306), "NOTA ESTRANEA", fontsize=14)  # il testo sfiora il bordo basso del riquadro
    pdf = tmp_path / "nota.pdf"
    doc.save(pdf)
    doc.close()

    def dark_pixels(masks: list) -> int:
        region = FigureRegion(bbox=(100.0, 100.0, 300.0, 300.0), kind="scontrino", masks=masks)
        pix = fitz.Pixmap(extract_images(pdf, 0, figures=[region])[-1].image_bytes)
        return sum(1 for x in range(pix.width) for y in range(pix.height) if sum(pix.pixel(x, y)) < 300)

    word_box = (105.0, 294.0, 215.0, 309.0)
    assert dark_pixels([word_box]) < dark_pixels([]) * 0.9  # senza lettere, restano il bordo e nient'altro


# --- frecce: punta, ordine delle punte, riga dello scontrino ---------------------------------------------------


def _sliver(x0: float, y0: float, x1: float, y1: float) -> DrawnShape:
    """Freccia come poligono sottile pieno dal punto (x0, y0) al punto (x1, y1)."""
    points = ((x0, y0), (x1, y1), (x1 + 1, y1), (x0 + 1, y0))
    rect = (min(x0, x1), min(y0, y1), max(x0, x1) + 1, max(y0, y1))
    return DrawnShape(rect, points, ("l", "l", "l", "l"), True)


def _box_shape(rect: tuple[float, float, float, float]) -> DrawnShape:
    corners = ((rect[0], rect[1]), (rect[2], rect[1]), (rect[2], rect[3]), (rect[0], rect[3]))
    return DrawnShape(rect, corners, ("re",), True)


def test_arrow_tip_is_the_end_farthest_from_the_box() -> None:
    box = (111.0, 81.0, 393.0, 102.0)
    arrow = _sliver(254.0, 103.0, 255.0, 176.0)

    assert arrow_tip(arrow, box) == (255.0, 176.0) or arrow_tip(arrow, box) == (256.0, 176.0)
    assert arrow_tip(arrow, box)[1] == 176.0


def test_arrow_with_rectangle_shaft_and_head_segments_has_its_tip_at_the_head() -> None:
    box = (426.0, 485.0, 552.0, 521.0)
    shaft = DrawnShape(
        (381.0, 500.0, 426.0, 504.0),
        ((381.0, 500.0), (426.0, 500.0), (426.0, 504.0), (381.0, 504.0), (387.0, 506.0), (381.0, 503.0), (381.0, 503.0), (387.0, 500.0)),
        ("re", "l", "l"),
        True,
    )

    assert arrow_tip(shaft, box)[0] == 381.0


def test_every_arrow_goes_to_the_nearest_box_and_filled_boxes_are_not_arrows() -> None:
    box_a, box_b = (111.0, 81.0, 393.0, 102.0), (45.0, 391.0, 230.0, 414.0)
    shapes = [_box_shape(box_a), _box_shape(box_b), _sliver(254.0, 103.0, 255.0, 176.0), _sliver(120.0, 330.0, 192.0, 390.0)]

    tips = arrow_tips(shapes, [box_a, box_b])

    assert tips[box_a][1] == 176.0 and tips[box_b][0] <= 121.0 + 1  # (120, 330) è la punta lontana da box_b


def _view_page():
    """Foto 200x200 con tre caselle (le spie) sotto, ognuna con la sua freccia verso la foto."""
    photo = (100.0, 100.0, 300.0, 300.0)
    boxes = {"Spia POWER": (240.0, 340.0, 300.0, 360.0), "Spia FINE CARTA": (100.0, 340.0, 160.0, 360.0), "Spia ANOMALIA": (170.0, 340.0, 230.0, 360.0)}
    words, shapes, rects = [], [], [photo]
    arrows = {"Spia FINE CARTA": (130.0, 339.0, 125.0, 280.0), "Spia ANOMALIA": (200.0, 339.0, 205.0, 280.0), "Spia POWER": (270.0, 339.0, 275.0, 280.0)}
    for label, box in boxes.items():
        rects.append(box)
        shapes.append(_box_shape(box))
        for i, part in enumerate(label.split()):
            words.append(_word(part, box[0] + 2 + i * 18, box[0] + 17 + i * 18, box[1] + 4))
        arrow = _sliver(*arrows[label])
        shapes.append(arrow)
        rects.append(arrow.rect)
    return photo, words, shapes, rects


def test_view_lists_the_labels_in_the_order_of_the_arrow_tips() -> None:
    photo, words, shapes, rects = _view_page()

    [view] = find_raster_figures(words, [photo], rects, shapes, 842.0)

    assert view.kind == "vista"
    assert view.ordered_labels() == ["Spia FINE CARTA", "Spia ANOMALIA", "Spia POWER"]  # da sinistra a destra
    assert view.blocks() == [
        "[Figura – elementi indicati dalle frecce, da sinistra a destra: Spia FINE CARTA; Spia ANOMALIA; Spia POWER]"
    ]
    assert len(view.all_words) == len(words)  # le caselle escono dal flusso


def test_view_splits_top_and_bottom_rows_and_keeps_boxes_without_arrow_apart() -> None:
    view = Panel(
        "vista",
        [_word("x", 0, 1, 0)],
        elements=[
            ("USCITA SCONTRINO", (255.0, 176.0)),
            ("VANO MMC", (420.0, 340.0)),
            ("Connettore PS2", (192.0, 330.0)),
            ("Foro ANTENNA", None),
        ],
    )

    assert view.blocks() == [
        "[Figura – elementi indicati dalle frecce. In alto, da sinistra a destra: USCITA SCONTRINO. "
        "In basso, da sinistra a destra: Connettore PS2; VANO MMC. Altri elementi: Foro ANTENNA]"
    ]


def test_photo_without_text_boxes_or_inside_a_receipt_is_not_a_view() -> None:
    photo = (100.0, 100.0, 300.0, 300.0)

    assert find_raster_figures([], [photo], [photo], [], 842.0) == []
    photo2, words, shapes, rects = _view_page()
    assert find_raster_figures(words, [photo2], rects, shapes, 842.0, taken=[(50.0, 50.0, 400.0, 400.0)]) == []


def test_receipt_callout_points_to_the_receipt_row_at_the_tip_of_its_arrow() -> None:
    words, rects = _receipt_page()
    words += [_word("CONTANTI", 80, 130, 480, "CourierNew")]
    arrow = _sliver(266.0, 538.0, 233.0, 540.0)
    shapes = [_box_shape(rect) for rect in rects[:2]] + [arrow]

    [panel] = find_panels(words, words, [*rects, arrow.rect], 842.0, shapes)

    assert panel.callout_targets == ["C.F. 01033470251"]
    assert panel.blocks()[1] == "[Indicazione sullo scontrino: STAMPA CODICE FISCALE → riga «C.F. 01033470251»]"


# --- lookup per etichetta di figura -----------------------------------------------------------------------------

from app.core.generation.rag_pipeline import RankedRetrieval, select_generation_context  # noqa: E402
from app.core.generation.schema import QueryTiming  # noqa: E402
from app.core.retrieval.hybrid_retrieval import match_label_chunk  # noqa: E402

_LABELS = {
    "viste": [
        "USCITA SCONTRINO",
        "Spia FINE CARTA",
        "Spia ANOMALIA STAMPANTE",
        "Spia POWER (acceso/spento)",
        "Tasto AVANZAMENTO CARTA (Feed) NOTA, simula anche il tasto CL (cancella), nel caso di errore.",
        "Connettore TASTIERA PS2",
        "INTERRUTTORE ON/OFF",
        "USB (colleg. PC)",
        "LAN (colleg. PC)",
        "SERIALE (colleg. PC)",
    ],
    "scontrino": ["STAMPA CODICE FISCALE"],
}


def test_a_word_in_a_single_label_finds_the_figure_chunk() -> None:
    assert match_label_chunk("Dove si trova la spia POWER?", _LABELS) == "viste"
    assert match_label_chunk("A cosa serve il tasto di avanzamento carta?", _LABELS) == "viste"
    assert match_label_chunk("Dove collego la tastiera?", _LABELS) == "viste"
    assert match_label_chunk("Come stampo il codice fiscale del cliente?", _LABELS) == "scontrino"


def test_a_word_in_several_labels_does_not_trigger_the_lookup() -> None:
    assert match_label_chunk("Come sostituisco la carta?", _LABELS) is None  # "carta": due etichette
    assert match_label_chunk("Dove si trova una spia?", _LABELS) is None  # "spia": tre
    assert match_label_chunk("Come prenoto una vacanza?", _LABELS) is None


def test_synonyms_connect_everyday_words_to_the_labels() -> None:
    assert match_label_chunk("Quali porte ci sono sul retro della cassa?", _LABELS) == "viste"  # usb, lan, seriale
    assert match_label_chunk("Come accendo la cassa?", _LABELS) == "viste"  # interruttore


def test_a_tie_between_two_figures_is_not_resolved_by_chance() -> None:
    labels = {"a": ["Spia POWER"], "b": ["Tasto POWER"]}

    assert match_label_chunk("Dove sta il power?", labels) is None


def _ranked_chunk(chunk_id: str) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, text="t", metadata={"section_path": chunk_id}, score=0.0)


def test_the_label_chunk_enters_the_context_even_beyond_the_top_ranks_and_below_the_cutoff() -> None:
    ranked = [(_ranked_chunk(f"c{i}"), 0.03 - i * 0.001) for i in range(4)] + [(_ranked_chunk("viste"), 0.02)]
    retrieval = RankedRetrieval(
        "Dove si trova la spia POWER?", "", [c for c, _ in ranked], ranked, None, None, "answer", QueryTiming(retrieval_seconds=0.1),
        label_chunk_id="viste",
    )

    context = select_generation_context(retrieval, get_settings())

    assert [c.chunk_id for c, _ in context][-1] == "viste"
    assert len(context) == 1  # i primi, tutti sotto il pavimento di confidenza, sono tagliati: resta la figura nominata


def test_the_same_figure_attached_to_two_sections_goes_to_the_one_whose_text_has_the_labels() -> None:
    labels = {"vista": ["INTERRUTTORE ON/OFF", "USB (colleg. PC)"], "display": ["INTERRUTTORE ON/OFF", "USB (colleg. PC)"]}
    texts = {"vista": "[Figura – elementi: INTERRUTTORE ON/OFF; USB (colleg. PC)]", "display": "PRINT! F è collegabile al display"}

    assert match_label_chunk("Dov'è l'interruttore di accensione?", labels) is None  # senza testi: a pari merito
    assert match_label_chunk("Dov'è l'interruttore di accensione?", labels, texts_by_chunk=texts) == "vista"
