from pathlib import Path

import pytest

from app.core.config import get_settings
from app.core.ingestion import manifest
from app.core.ingestion.manifest import (
    ClarificationOption,
    DocumentConfig,
    SimilarOperations,
)
from app.core.retrieval.clarification import find_clarification
from app.core.retrieval.hybrid_retrieval import RetrievedChunk

GROUP = SimilarOperations(
    chiarimento="Quale operazione ti serve?",
    precisano=["ultimo", "articolo", "tutto", "merce", "credito"],
    opzioni=[
        ClarificationOption(domanda="Come annullo l'ultimo articolo?", sezioni=["4.10.2"], attivatori=["annull"]),
        ClarificationOption(domanda="Come storno un articolo?", sezioni=["4.10.3"], attivatori=["storn", "annull"]),
        ClarificationOption(domanda="Come annullo tutto lo scontrino?", sezioni=["4.10.4"], attivatori=["storn", "annull"]),
        ClarificationOption(domanda="Come registro un reso merce?", sezioni=["4.9"], attivatori=["reso", "restitu"]),
        ClarificationOption(domanda="Come emetto una nota di credito?", sezioni=["4.13"], attivatori=["reso", "restitu"]),
    ],
)


@pytest.fixture(autouse=True)
def config(monkeypatch):
    doc = DocumentConfig(file="manuale.pdf", operazioni_simili=[GROUP])
    monkeypatch.setattr(manifest, "get_document_config", lambda doc_id, settings=None: doc)
    monkeypatch.setattr("app.core.retrieval.clarification.get_document_config", lambda doc_id, settings=None: doc)


def _ranked(section: str, score: float) -> list[tuple[RetrievedChunk, float]]:
    chunk = RetrievedChunk(chunk_id="c", text="", metadata={"doc_id": "printf", "section_path": section}, score=0)
    return [(chunk, score)]


def test_generic_word_for_several_operations_asks_which_one() -> None:
    clarification = find_clarification("Come faccio uno storno?", _ranked("6.3 LETTURE DGFE", 0.33), get_settings())
    assert clarification.options == ["Come storno un articolo?", "Come annullo tutto lo scontrino?"]
    restituire = find_clarification("Il cliente vuole restituire un prodotto", _ranked("4.13 NOTA DI CREDITO", 0.53))
    assert restituire.options == ["Come registro un reso merce?", "Come emetto una nota di credito?"]


def test_a_word_that_picks_the_operation_means_no_question() -> None:
    for query in ("Come annullo l'ultimo articolo?", "Come annullo tutto lo scontrino in corso?", "Come si fa un reso merce?"):
        assert find_clarification(query, _ranked("4.10.2 TASTO ANNULLO", 0.7)) is None


def test_every_option_question_is_itself_unambiguous() -> None:
    for option in GROUP.opzioni:
        assert find_clarification(option.domanda, _ranked(f"{option.sezioni[0]} X", 0.2)) is None


def test_a_question_clearly_about_something_else_is_answered() -> None:
    # "annullo" attiva le opzioni, ma il primo risultato è la fattura interna con punteggio alto.
    assert find_clarification("Come annullo una fattura interna?", _ranked("4.14 FATTURA INTERNA", 0.81)) is None


def test_short_triggers_match_only_whole_words() -> None:
    assert find_clarification("Mi serve il resoconto della giornata", _ranked("5.1 LETTURA", 0.2)) is None


REAL_MANIFEST = Path(__file__).resolve().parent.parent / "app" / "config" / "documents.yaml"


def test_real_manifest_options_are_unambiguous(monkeypatch) -> None:
    config = manifest._load_manifest(str(REAL_MANIFEST), REAL_MANIFEST.stat().st_mtime)["printf"]
    monkeypatch.setattr("app.core.retrieval.clarification.get_document_config", lambda doc_id, settings=None: config)
    for group in config.operazioni_simili:
        for option in group.opzioni:
            assert find_clarification(option.domanda, _ranked(f"{option.sezioni[0]} X", 0.2)) is None, option.domanda
