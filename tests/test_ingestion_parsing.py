from app.core.ingestion.parsing import (
    PageContent,
    detect_boilerplate,
    detect_page_labels,
    strip_boilerplate,
)


def _page(page_number: int, text: str) -> PageContent:
    return PageContent(
        page_number=page_number,
        text=text,
        words=[],
        width=595.0,
        height=842.0,
        char_density=1.0,
        is_scanned=False,
    )


def test_boilerplate_footer_with_trailing_page_number_is_stripped() -> None:
    # Il footer include il numero di pagina appiccicato senza separatore:
    # cambia da pagina a pagina, quindi l'hash della riga intera non è mai
    # identico — deve essere normalizzato prima dell'hash per essere
    # riconosciuto come boilerplate ricorrente.
    pages = [
        _page(0, "Contenuto pagina uno\nRCH GROUP si riserva di modificare il presente manuale. 3"),
        _page(1, "Contenuto pagina due\nRCH GROUP si riserva di modificare il presente manuale. 4"),
        _page(2, "Contenuto pagina tre\nRCH GROUP si riserva di modificare il presente manuale. 5"),
    ]
    boilerplate = detect_boilerplate(pages, top_n_lines=2, min_page_ratio=0.8)
    cleaned = strip_boilerplate(pages[0].text, boilerplate)
    assert "RCH GROUP" not in cleaned
    assert "Contenuto pagina uno" in cleaned


def _footer_pages(footers: list[str]) -> list[PageContent]:
    # Testo senza cifre finali: una riga ricorrente che termina con l'indice sembrerebbe un footer numerato.
    return [_page(i, f"Titolo\nContenuto della pagina {'ABCDEFGH'[i]}\n{footer}") for i, footer in enumerate(footers)]


def test_page_labels_come_from_the_footer_number() -> None:
    # Come nel manuale PRINT! F: copertina senza numero, poi numero stampato = indice PDF.
    footer = "RCH GROUP si riserva di modificare il presente manuale. {}"
    pages = _footer_pages(["MANUALE OPERATIVO", *(footer.format(n) for n in range(1, 6))])
    boilerplate = detect_boilerplate(pages, top_n_lines=2, min_page_ratio=0.8)

    labels = detect_page_labels(pages, boilerplate, top_n_lines=2)

    assert labels == {0: 1, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}


def test_page_labels_fill_pages_without_a_readable_number() -> None:
    # Numerazione che parte da 10 all'indice 0; la pagina 2 (scannerizzata) non ha footer leggibile.
    pages = _footer_pages(["10", "11", "", "13"])

    assert detect_page_labels(pages, set(), top_n_lines=2) == {0: 10, 1: 11, 2: 12, 3: 13}


def test_page_labels_ignore_a_fixed_number_and_fall_back_to_the_pdf_page() -> None:
    # Un anno in fondo al footer non è un numero di pagina: stessa cifra su ogni pagina.
    pages = _footer_pages(["Copyright 2012"] * 4)
    boilerplate = detect_boilerplate(pages, top_n_lines=2, min_page_ratio=0.8)

    assert detect_page_labels(pages, boilerplate, top_n_lines=2) == {0: 1, 1: 2, 2: 3, 3: 4}
