from app.core.retrieval.hybrid_retrieval import glossary_term, match_glossary_chunk

TERMS = {
    "gls-fiscalizzazione": "fiscalizzazione",
    "gls-reso": "reso",
    "gls-fondo-cassa": "fondo cassa",
    "gls-reparto": "reparto",
}
TITLES = ["4.9 RESO MERCE", "3.3 PROGRAMMAZIONE REPARTI", "4.12.1 STAMPA CODICE FISCALE"]


def test_glossary_term_drops_the_parenthesis_and_the_definition() -> None:
    assert glossary_term("reparto (merceologico): raggruppamento di merci") == "reparto"
    assert glossary_term("MMC (Multi media card) WOCF: supporto") == "mmc wocf"


def test_a_term_found_only_in_the_glossary_is_matched() -> None:
    assert match_glossary_chunk("Come faccio la fiscalizzazione della cassa?", TERMS, TITLES) == "gls-fiscalizzazione"
    assert match_glossary_chunk("Che cos'è il fondo cassa?", TERMS, TITLES) == "gls-fondo-cassa"


def test_a_term_that_is_also_a_section_title_is_left_to_the_retrieval() -> None:
    assert match_glossary_chunk("Come faccio il reso?", TERMS, TITLES) is None
    assert match_glossary_chunk("Come programmo i reparti?", TERMS, TITLES) is None  # "reparti" ha la stessa radice


def test_no_match_or_more_than_one_match_gives_nothing() -> None:
    assert match_glossary_chunk("Come stampo la chiusura?", TERMS, TITLES) is None
    assert match_glossary_chunk("fiscalizzazione e fondo cassa", TERMS, TITLES) is None


def test_glossary_note_names_the_term_and_points_to_who_performs_it() -> None:
    from app.core.generation.rag_pipeline import _glossary_note
    from app.core.retrieval.hybrid_retrieval import RetrievedChunk

    chunk = RetrievedChunk(chunk_id="gls-fiscalizzazione", text="fiscalizzazione: operazione del tecnico", metadata={}, score=0.0)
    note = _glossary_note(chunk)
    assert "«fiscalizzazione»" in note and "tecnico di assistenza" in note
