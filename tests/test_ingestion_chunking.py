from app.core.ingestion.chunking import (
    ChunkType,
    _build_image_refs,
    chunk_document,
    detect_sections,
    is_step_procedure,
    split_at_step_boundaries,
)
from app.core.ingestion.metadata import ComplianceNote
from app.core.ingestion.parsing import ExtractedImage, PageContent

_SAMPLE_TEXT = """1 Introduzione
Questo manuale descrive l'uso del registratore di cassa.

3.3 Programmazione reparti
Per programmare un reparto segui questi passi:
A) Premi il tasto MENU
B) Seleziona Reparti
C) Inserisci il codice del reparto

7 Lista messaggi di errore
E01 - Carta esaurita
E02 - Cassetto bloccato

10.2 Glossario
Scontrino: Documento fiscale emesso al cliente
Reparto: Categoria merceologica di prodotto

4.1 Impostazioni data e ora
Per configurare data e ora:
A) Accedi al menu Impostazioni
B) Seleziona Data/Ora
C) Conferma con OK

8 Verifiche di conformità
Il layout scontrino deve riportare la dicitura lotteria (richiede ruolo Supervisore).
"""


def _sample_page() -> PageContent:
    return PageContent(
        page_number=0,
        text=_SAMPLE_TEXT,
        words=[],
        width=595.0,
        height=842.0,
        char_density=1.0,
        is_scanned=False,
    )


def test_detect_sections_finds_all_headings() -> None:
    sections = detect_sections([_sample_page()])
    paths = [s.path for s in sections]
    assert paths == [
        "1 Introduzione",
        "3.3 Programmazione reparti",
        "7 Lista messaggi di errore",
        "10.2 Glossario",
        "4.1 Impostazioni data e ora",
        "8 Verifiche di conformità",
    ]


def test_detect_sections_keeps_text_before_first_heading() -> None:
    # Prima di questo fix, il testo prima della prima intestazione numerata
    # veniva scartato riga per riga (osservato su un manuale reale: la
    # pagina con l'elenco del contenuto della confezione, prima del
    # capitolo "1 ..." spariva del tutto).
    page = PageContent(
        page_number=0,
        text="L'imballo contiene i seguenti materiali:\nPRINT! F\nManuale operativo\n\n1 Introduzione\nTesto del capitolo.\n",
        words=[],
        width=595.0,
        height=842.0,
        char_density=10.0,
        is_scanned=False,
        lines=[],
    )
    sections = detect_sections([page])
    assert sections[0].path == "0 INTRODUZIONE"
    assert "L'imballo contiene i seguenti materiali" in sections[0].text
    assert sections[1].path == "1 Introduzione"


def test_detect_sections_no_leading_section_when_no_front_matter() -> None:
    sections = detect_sections([_sample_page()])
    assert sections[0].path == "1 Introduzione"


def test_chunk_document_differentiates_types() -> None:
    sections = detect_sections([_sample_page()])
    chunks = chunk_document(doc_id="doc1", doc_version="1", sections=sections)

    by_type: dict[str, list] = {}
    for chunk in chunks:
        by_type.setdefault(chunk.metadata.chunk_type.value, []).append(chunk)

    # 1 chunk generale (Introduzione), 1 chunk procedura (mai spezzata A-B-C)
    assert len(by_type[ChunkType.GENERAL.value]) == 1
    assert len(by_type[ChunkType.PROCEDURE.value]) == 1
    procedure_text = by_type[ChunkType.PROCEDURE.value][0].text
    assert "A) Premi" in procedure_text
    assert "B) Seleziona" in procedure_text
    assert "C) Inserisci" in procedure_text

    # 1 codice errore = 1 chunk, mai raggruppati
    error_chunks = by_type[ChunkType.ERROR_CODE.value]
    assert {c.metadata.error_code for c in error_chunks} == {"E01", "E02"}
    assert len(error_chunks) == 2

    # 1 termine di glossario = 1 chunk
    glossary_chunks = by_type[ChunkType.GLOSSARY.value]
    assert len(glossary_chunks) == 2

    # configurazione occasionale: mai spezzata la sequenza A-B-C, come procedure
    config_chunks = by_type[ChunkType.CONFIGURATION.value]
    assert len(config_chunks) == 1
    assert all(marker in config_chunks[0].text for marker in ("A) Accedi", "B) Seleziona", "C) Conferma"))

    # verifica di conformità: chunk type dedicato. Gli avvisi vengono solo da documents.yaml,
    # mai da parole chiave del testo ("richiede ruolo Supervisore" non basta).
    compliance_chunks = by_type[ChunkType.COMPLIANCE.value]
    assert len(compliance_chunks) == 1
    assert compliance_chunks[0].metadata.compliance_warning is None


def test_chunk_document_attaches_page_labels_and_section_notices() -> None:
    sections = detect_sections([_sample_page()])
    procedure = next(s for s in sections if s.path.startswith("3"))
    note = ComplianceNote(kind="fiscale", text="Operazione fiscale.")

    chunks = chunk_document(
        doc_id="doc1",
        doc_version="1",
        sections=sections,
        page_labels={0: 7},
        compliance_notes={procedure.path: [note]},
    )

    assert {c.metadata.page_label_start for c in chunks} == {7}
    noted = [c for c in chunks if c.metadata.compliance_notes]
    assert [c.metadata.section_path for c in noted] == [procedure.path]
    assert noted[0].metadata.compliance_warning == "Operazione fiscale: Operazione fiscale."


def test_chunk_ids_are_deterministic_for_idempotency() -> None:
    sections = detect_sections([_sample_page()])
    chunks_a = chunk_document(doc_id="doc1", doc_version="1", sections=sections)
    chunks_b = chunk_document(doc_id="doc1", doc_version="1", sections=sections)
    assert [c.metadata.chunk_id for c in chunks_a] == [c.metadata.chunk_id for c in chunks_b]


def test_toc_page_with_wrapped_heading_is_skipped_entirely() -> None:
    # Un titolo di capitolo lungo va a capo nel sommario: la prima riga
    # ("6 Capitolo lungo...") non ha puntini e passerebbe come heading vero
    # se non si riconosce l'intera pagina come sommario.
    toc_text = "\n".join(
        [
            "4.9 Reso merce...........................................................42",
            "6 Capitolo lungo che va a capo nel sommario",
            "senza puntini sulla prima riga......................................... 58",
            "7 Lista messaggi di errore............................................ 64",
            "RCH GROUP si riserva di modificare il presente manuale. 3",
        ]
    )
    toc_page = PageContent(
        page_number=0, text=toc_text, words=[], width=595.0, height=842.0, char_density=1.0, is_scanned=False
    )
    real_page = PageContent(
        page_number=1,
        text="1 Descrizione generale\nTesto reale del capitolo.",
        words=[],
        width=595.0,
        height=842.0,
        char_density=1.0,
        is_scanned=False,
    )
    sections = detect_sections([toc_page, real_page])
    assert [s.path for s in sections] == ["1 Descrizione generale"]


def test_step_style_with_period_is_recognized() -> None:
    # Il manuale reale usa sia "1) testo" che "1. testo" per i passi.
    assert is_step_procedure("1. Scollegare la scheda\n2. Individuare le piazzole\n3. Saldare")


def _section_on_page(page_number: int, title: str = "1.3 VISTE"):
    page = PageContent(
        page_number=page_number,
        text=title + "\ntesto",
        words=[],
        width=595.0,
        height=842.0,
        char_density=1.0,
        is_scanned=False,
    )
    return detect_sections([page])[0]


def test_figure_caption_is_short_and_the_callout_labels_stay_apart() -> None:
    section = _section_on_page(6)
    image = ExtractedImage(
        page=6,
        bbox=(49, 81, 547, 398),
        image_bytes=b"",
        ext="png",
        labels=["USCITA SCONTRINO", "Connettore TASTIERA PS2", "VANO MMC (DGFE)"],
    )

    [ref] = _build_image_refs("printf", section, "testo senza figure", {6: [image]}, None, {6: 6})

    assert ref.description == "Figura – VISTE"  # né l'elenco delle etichette né pagina e numero di sezione (il modello li copia)
    assert ref.labels == ["USCITA SCONTRINO", "Connettore TASTIERA PS2", "VANO MMC (DGFE)"]
    assert ref.kind == "figura"


def test_explicit_figure_reference_is_the_caption_of_figures_only() -> None:
    section = _section_on_page(6)
    receipt = ExtractedImage(page=6, bbox=(75, 377, 375, 602), image_bytes=b"", ext="png", kind="scontrino")
    figure = ExtractedImage(page=6, bbox=(100, 100, 400, 300), image_bytes=b"", ext="png")

    refs = _build_image_refs("printf", section, "Premere il tasto (Fig.1) per aprire", {6: [receipt, figure]}, None, {6: 6})

    assert refs[0].description == "Scontrino d'esempio – VISTE" and refs[0].kind == "scontrino"
    assert "Fig.1" in refs[1].description  # lo scontrino non consuma il riferimento della figura


def test_split_at_step_boundaries_never_cuts_mid_step() -> None:
    text = "\n".join(
        [
            "A) primo passo con testo abbastanza lungo da contare parole extra qui",
            "B) secondo passo anche questo con diverse parole per il conteggio",
            "C) terzo passo finale con altre parole di riempimento per il test",
        ]
    )
    pieces = split_at_step_boundaries(text, max_tokens=10)
    # ogni pezzo deve iniziare con un marcatore di step, mai a metà riga
    for piece in pieces:
        first_line = piece.splitlines()[0]
        assert first_line.startswith(("A)", "B)", "C)"))
