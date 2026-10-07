from app.core.ingestion.chunking import detect_error_codes, detect_glossary_entries, detect_sections
from app.core.ingestion.parsing import PageContent, compose_with_panels, find_panels, reorder_columns


def _word(text: str, x0: float, x1: float, top: float) -> dict:
    return {"text": text, "x0": x0, "x1": x1, "top": top, "bottom": top + 10}


def _two_column_words() -> list[dict]:
    """Pannello a sinistra (x 80-250) e passi a destra (x 400-560), righe non allineate in verticale."""
    words = [_word("Titolo", 80, 500, 100)]  # riga a larghezza piena: attraversa il corridoio
    for i in range(8):
        words.append(_word(f"display{i}", 80, 250, 200 + i * 40))
        words.append(_word(f"passo{i}", 400, 560, 210 + i * 40))
        words.append(_word(f"segue{i}", 400, 560, 225 + i * 40))
    words.append(_word("Chiusura", 80, 520, 600))
    return words


def test_reorder_columns_reads_left_column_then_right() -> None:
    text = reorder_columns(_two_column_words(), 595.0, 842.0)

    assert text is not None
    lines = text.splitlines()
    assert lines[0] == "Titolo" and lines[-1] == "Chiusura"
    left = [line for line in lines if line.startswith("display")]
    right = [line for line in lines if line.startswith(("passo", "segue"))]
    assert lines.index(left[-1]) < lines.index(right[0])
    assert sorted(text.split()) == sorted(w["text"] for w in _two_column_words())


def test_reorder_columns_leaves_single_column_pages_alone() -> None:
    words = [_word(f"parola{i}", 80, 500, 100 + i * 20) for i in range(15)]

    assert reorder_columns(words, 595.0, 842.0) is None


def _text_item(text: str, x0: float, x1: float, top: float, font: str = "Arial") -> dict:
    return {**_word(text, x0, x1, top), "fontname": font}


def _page_with_displays() -> tuple[list[dict], list[dict], list[tuple[float, float, float, float]]]:
    """Come la 3.11: riquadri a sinistra (x 58-228, con la freccia sotto), passi A) B) a destra, spazio di soli 18 pt."""
    words, rects = [], []
    for i, (label, value) in enumerate([("GIORNO", "24"), ("MESE", "05")]):
        top = 180 + i * 70
        words += [
            _text_item(label, 66, 120, top + 5, "LucidaConsole"),
            _text_item(":", 125, 137, top + 5, "LucidaConsole"),
            _text_item(value, 185, 215, top + 19, "LucidaConsole"),
            _text_item("A)" if i == 0 else "B)", 246, 258, top),
            _text_item("Inserire", 268, 320, top),
            _text_item("corrente", 268, 320, top + 14),
        ]
        rects.append((58.0, float(top), 228.0, float(top + 70)))  # riquadro + freccia: arriva sotto il riquadro
    return words, words[:], rects


def test_find_panels_takes_only_the_monospace_words_of_each_box() -> None:
    words, chars, rects = _page_with_displays()
    # testo normale sotto la freccia dell'ultimo riquadro, ma dentro il suo tracciato
    words.append(_text_item("Il", 60, 70, 235))
    chars.append(_text_item("Il", 60, 70, 235))

    panels = find_panels(words, chars, rects)

    assert [p.kind for p in panels] == ["display", "display"]
    assert [[w["text"] for w in p.words] for p in panels] == [["GIORNO", ":", "24"], ["MESE", ":", "05"]]


def test_find_panels_ignores_boxes_without_monospace_text_and_boxes_that_are_too_large() -> None:
    words = [_text_item("REPARTO", 70, 120, 100), _text_item("2", 130, 140, 100)]
    rects = [(60.0, 90.0, 150.0, 120.0), (0.0, 0.0, 595.0, 842.0)]

    assert find_panels(words, words, rects) == []


def test_find_panels_reads_a_receipt_in_courier() -> None:
    words = [_text_item("RAGIONE", 350, 400, 300, "CourierNew,Bold"), _text_item("SOCIALE", 405, 450, 300, "CourierNew,Bold")]
    words += [_text_item("TOTALE", 350, 390, 320, "CourierNew"), _text_item("5,00", 480, 510, 320, "CourierNew")]

    [panel] = find_panels(words, words, [(336.0, 294.0, 541.0, 539.0)])

    assert panel.kind == "scontrino"
    assert panel.blocks() == ["[Scontrino d'esempio (immagine allegata): RAGIONE SOCIALE | TOTALE 5,00]"]


def test_compose_puts_each_display_after_the_step_it_sits_next_to() -> None:
    words, chars, rects = _page_with_displays()

    text = compose_with_panels(words, find_panels(words, chars, rects))

    assert text.splitlines() == [
        "A) Inserire",
        "corrente",
        "[Display: GIORNO : 24]",
        "B) Inserire",
        "corrente",
        "[Display: MESE : 05]",
    ]


def test_compose_keeps_a_paragraph_whole_around_a_receipt() -> None:
    body = [_text_item(f"riga{i}", 57, 320, 300 + i * 13) for i in range(6)]
    body.append(_text_item("Dopo", 57, 320, 420))  # nuovo paragrafo: spazio più largo di una riga
    receipt = [_text_item("RAGIONE", 350, 400, 310, "CourierNew"), _text_item("TOTALE", 350, 390, 350, "CourierNew")]

    text = compose_with_panels(body + receipt, find_panels(body + receipt, body + receipt, [(336.0, 294.0, 541.0, 539.0)]))

    lines = text.splitlines()
    assert lines[:6] == [f"riga{i}" for i in range(6)]  # il paragrafo non è interrotto
    assert lines[6].startswith("[Scontrino d'esempio") and lines[7] == "Dopo"


def test_glossary_entry_takes_the_page_it_starts_on() -> None:
    pages = [
        PageContent(0, "10.2 GLOSSARIO\nstorno : correzione di un'operazione", [], 595.0, 842.0, 1.0, False),
        PageContent(1, "totalizzatore : unità di memoria\nMMC : supporto non riscrivibile", [], 595.0, 842.0, 1.0, False),
    ]

    sections = detect_sections(pages)
    entries = {e.term: e.page for e in detect_glossary_entries(sections)}

    assert entries == {"storno": 0, "totalizzatore": 1, "MMC": 1}


def test_key_sequence_row_is_not_a_section_heading() -> None:
    page = PageContent(
        0,
        "4.3 REGISTRARE QUANTITA MULTIPLE\nEs.: 3 articoli\n3 X 1 5 00 REPARTO 1\nSul display\n1.5 TASTIERA 40 TASTI\ntesto",
        [], 595.0, 842.0, 1.0, False,
    )

    assert [s.path for s in detect_sections([page])] == ["4.3 REGISTRARE QUANTITA MULTIPLE", "1.5 TASTIERA 40 TASTI"]


def test_error_entry_takes_the_page_it_starts_on() -> None:
    pages = [
        PageContent(0, "7 LISTA MESSAGGI DI ERRORE\nE01 - Carta esaurita", [], 595.0, 842.0, 1.0, False),
        PageContent(1, "E02 - Cassetto bloccato", [], 595.0, 842.0, 1.0, False),
    ]

    entries = {e.code: e.page for e in detect_error_codes(detect_sections(pages))}

    assert entries == {"E01": 0, "E02": 1}
