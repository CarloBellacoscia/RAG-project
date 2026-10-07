from pathlib import Path

import pytest

from app.core.ingestion.chunking import detect_sections
from app.core.ingestion.manifest import (
    DocumentConfig,
    ManualNotice,
    _load_manifest,
    build_compliance_notes,
    in_sections,
    section_number,
)
from app.core.ingestion.parsing import (
    PageContent,
    detect_boilerplate,
    extract_pdf_pages,
    strip_boilerplate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MANUAL = REPO_ROOT / "app" / "data" / "printf-manuale.pdf"
MANIFEST = REPO_ROOT / "app" / "config" / "documents.yaml"

SECTIONS = [
    ("1.2 NORME DI SICUREZZA", "Gli scontrini di chiusura giornaliera devono essere conservati per 10 anni dalla data di\nemissione.", 5, 6),
    ("6.1 CHIUSURA FISCALE GIORNALIERA", "Premere [CONTANTI].", 59, 60),
    ("6.3.1 SCARICO DEL GIORNALE ELETTRONICO", "Collegare il PC.", 63, 64),
    ("60 SEZIONE INVENTATA", "testo", 70, 71),
    ("2.1 SOSTITUZIONE DEL ROTOLO SCONTRINO", "Aprire il coperchio.", 11, 12),
]


def _config(**overrides) -> DocumentConfig:
    values = {
        "file": "manuale.pdf",
        "nota_normativa": "Manuale del 2012.",
        "sezioni_fiscali": ["6"],
        "avvisi": [
            ManualNotice(
                sezioni=["6.1"],
                fonte="1.2",
                testo="Gli scontrini di chiusura giornaliera devono essere conservati per 10 anni dalla data di emissione",
            )
        ],
    }
    return DocumentConfig(**{**values, **overrides})


def test_section_number_and_subsections() -> None:
    assert section_number("2.2.1 SOSTITUZIONE GIORNALE ELETTRONICO (DGFE)") == "2.2.1"
    assert section_number("GLOSSARIO") is None
    assert in_sections("6.3.1 SCARICO", ["6"])
    assert not in_sections("60 SEZIONE", ["6"])
    assert not in_sections("2.10 ALTRO", ["2.1"])


def test_fiscal_sections_get_the_regulatory_note_and_listed_sections_the_manual_quote() -> None:
    notes = build_compliance_notes(_config(), SECTIONS)

    assert [n.kind for n in notes["6.1 CHIUSURA FISCALE GIORNALIERA"]] == ["fiscale", "manuale"]
    quote = notes["6.1 CHIUSURA FISCALE GIORNALIERA"][1]
    assert (quote.source_section, quote.source_page, quote.source_pdf_page) == ("1.2 NORME DI SICUREZZA", 5, 6)
    assert [n.kind for n in notes["6.3.1 SCARICO DEL GIORNALE ELETTRONICO"]] == ["fiscale"]
    assert "60 SEZIONE INVENTATA" not in notes
    assert "2.1 SOSTITUZIONE DEL ROTOLO SCONTRINO" not in notes


def test_a_notice_not_found_in_its_source_section_stops_ingestion() -> None:
    wrong = ManualNotice(sezioni=["6.1"], fonte="1.2", testo="devono essere conservati per 5 anni")
    with pytest.raises(ValueError, match="non trovato"):
        build_compliance_notes(_config(avvisi=[wrong]), SECTIONS)


def test_no_config_means_no_notices() -> None:
    assert build_compliance_notes(None, SECTIONS) == {}


@pytest.mark.skipif(not MANUAL.exists(), reason="manuale PDF non presente")
def test_every_notice_of_the_real_manifest_is_quoted_from_the_manual() -> None:
    pages = extract_pdf_pages(MANUAL)
    boilerplate = detect_boilerplate(pages)
    cleaned = [
        PageContent(p.page_number, strip_boilerplate(p.text, boilerplate), p.words, p.width, p.height,
                    p.char_density, p.is_scanned, p.lines)
        for p in pages
    ]
    sections = [(s.path, s.text, s.page_start, s.page_start + 1) for s in detect_sections(cleaned)]
    config = _load_manifest(str(MANIFEST), MANIFEST.stat().st_mtime)["printf"]

    notes = build_compliance_notes(config, sections)

    date_notes = next(v for k, v in notes.items() if k.startswith("3.11 "))
    assert any("Non modificare la DATA" in n.text for n in date_notes)
