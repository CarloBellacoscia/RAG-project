"""Test delle funzioni pure di `scripts/evaluate.py` (rilevanza, metriche) e del set di domande."""
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "evaluate.py"
_spec = importlib.util.spec_from_file_location("rag_evaluate_script", _SCRIPT)
evaluate = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = evaluate  # richiesto da @dataclass, che risolve il modulo della classe
_spec.loader.exec_module(evaluate)


@dataclass
class _Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


def _question(**kwargs) -> "evaluate.Question":
    base = {"id": "q", "domanda": "?", "categoria": "procedura", "esito_atteso": "risposta"}
    return evaluate.Question(**{**base, **kwargs})


def test_section_number_reads_leading_number_only() -> None:
    assert evaluate.section_number("4.10.3 OPERAZIONE DI STORNO") == "4.10.3"
    assert evaluate.section_number("6 CHIUSURA FISCALE") == "6"
    assert evaluate.section_number("0 INTRODUZIONE") == "0"
    assert evaluate.section_number("errori") is None
    assert evaluate.section_number(None) is None


def test_is_relevant_matches_exact_section_not_prefix() -> None:
    q = _question(sezioni=["4.3"])
    assert evaluate.is_relevant(q, _Chunk("", {"section_path": "4.3 REGISTRARE QUANTITA’ MULTIPLE"}))
    # La sezione fantasma "3 X 1 5 00 REPARTO 1" non conta come 4.3, né la 4.3.1 ipotetica.
    assert not evaluate.is_relevant(q, _Chunk("", {"section_path": "3 X 1 5 00 REPARTO 1"}))
    assert not evaluate.is_relevant(q, _Chunk("", {"section_path": "4.3.1 ALTRO"}))


def test_is_relevant_matches_error_code_and_glossary_term() -> None:
    q = _question(codici=["E60"], termini=["fondo cassa"])
    assert evaluate.is_relevant(q, _Chunk("E60: FINE CARTA", {"error_code": "E60", "section_path": "7 LISTA"}))
    assert not evaluate.is_relevant(q, _Chunk("E61: TESTINA", {"error_code": "E61", "section_path": "7 LISTA"}))
    glossary = {"chunk_type": "glossary", "section_path": "10.2 GLOSSARIO"}
    assert evaluate.is_relevant(q, _Chunk("fondo cassa: dotazione iniziale", glossary))
    assert not evaluate.is_relevant(q, _Chunk("reso: ritorno di merce", glossary))


def test_first_relevant_rank_is_one_based() -> None:
    q = _question(sezioni=["2.1"])
    chunks = [_Chunk("", {"section_path": "1.3 VISTE"}), _Chunk("", {"section_path": "2.1 SOSTITUZIONE"})]
    assert evaluate.first_relevant_rank(q, chunks) == 2
    assert evaluate.first_relevant_rank(q, chunks[:1]) is None


@pytest.mark.parametrize(
    ("expected", "decision", "ok"),
    [
        ("risposta", "answer", True),
        ("risposta", "low_confidence", False),
        ("fallback", "low_confidence", True),
        ("fallback", "answer", False),
        ("disambiguazione", "disambiguation", True),
        ("disambiguazione", "answer", False),
    ],
)
def test_retrieval_outcome_ok(expected: str, decision: str, ok: bool) -> None:
    assert evaluate.retrieval_outcome_ok(expected, decision) is ok


def test_percentile_nearest_rank() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert evaluate.percentile(values, 50) == 3.0
    assert evaluate.percentile(values, 95) == 6.0
    assert evaluate.percentile([], 50) is None


def _result(esito_atteso: str, decisione: str, rank_ibrido, rank_rerank, ha_obiettivi: bool = True) -> dict:
    return {
        "esito_atteso": esito_atteso,
        "decisione": decisione,
        "decisione_ok": evaluate.retrieval_outcome_ok(esito_atteso, decisione),
        "ok_prima_della_generazione": evaluate.retrieval_outcome_ok(esito_atteso, decisione)
        and (esito_atteso != "risposta" or rank_rerank == 1),
        "ha_obiettivi": ha_obiettivi,
        "rank_ibrido": rank_ibrido,
        "rank_rerank": rank_rerank,
        "tempi": {"retrieval": 0.1, "rerank": 0.2, "totale_retrieval": 0.3},
    }


def test_aggregate_retrieval_metrics() -> None:
    results = [
        _result("risposta", "answer", 1, 1),
        _result("risposta", "low_confidence", 4, 4),
        _result("risposta", "answer", None, None),
        _result("fallback", "answer", None, None, ha_obiettivi=False),
    ]
    summary = evaluate.aggregate(results, "retrieval")

    assert summary["domande_con_obiettivi"] == 3
    assert summary["hit@1"]["n"] == 1
    assert summary["hit@3"]["n"] == 1
    assert summary["hit@5"]["n"] == 2
    assert summary["recall@candidati"]["n"] == 2
    assert summary["mrr"] == round((1 + 1 / 4) / 3, 3)
    assert summary["fallback_indebiti"] == 1
    # Nel risultato sintetico "arriva al modello" equivale a rank 1: solo la prima domanda.
    assert summary["risposta_possibile"]["n"] == 1
    assert summary["risposta_possibile"]["su"] == 3
    assert summary["procede_su_fuori_ambito"] == 1


def test_load_questions_rejects_fallback_with_targets(tmp_path: Path) -> None:
    path = tmp_path / "q.yaml"
    path.write_text(
        "domande:\n  - {id: a, domanda: x, categoria: c, esito_atteso: fallback, sezioni: ['1']}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="fallback"):
        evaluate.load_questions(path)


def test_load_questions_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "q.yaml"
    path.write_text(
        "domande:\n"
        "  - {id: a, domanda: x, categoria: c, esito_atteso: risposta, sezioni: ['1']}\n"
        "  - {id: a, domanda: y, categoria: c, esito_atteso: risposta, sezioni: ['2']}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicati"):
        evaluate.load_questions(path)


def _write_question(tmp_path: Path, extra: str, outcome: str = "risposta", targets: str = ", sezioni: ['1']") -> Path:
    path = tmp_path / "q.yaml"
    path.write_text(
        f"domande:\n  - {{id: a, domanda: x, categoria: c, esito_atteso: {outcome}{targets}, {extra}}}\n",
        encoding="utf-8",
    )
    return path


def test_load_questions_reads_expected_answer(tmp_path: Path) -> None:
    path = _write_question(tmp_path, "risposta_attesa: {risposta: \"1. 3 CHIAVE.\\n2. CONTANTI.\", non_deve: [y]}")
    _, questions = evaluate.load_questions(path)
    assert questions[0].risposta_attesa == {"risposta": "1. 3 CHIAVE.\n2. CONTANTI.", "non_deve": ["y"]}


@pytest.mark.parametrize(
    "extra, message",
    [
        ("risposta_attesa: {passi: [a]}", "sconosciute"),
        ("risposta_attesa: {risposta: ok, non_deve: a}", "lista di stringhe"),
        ("risposta_attesa: {risposta: ok, non_deve: ['']}", "lista di stringhe"),
        ("risposta_attesa: {risposta: 3}", "testo non vuoto"),
        ("risposta_attesa: {non_deve: [x]}", "testo non vuoto"),
        ("risposta_attesa: [a]", "dizionario"),
    ],
)
def test_load_questions_rejects_invalid_expected_answer(tmp_path: Path, extra: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate.load_questions(_write_question(tmp_path, extra))


def test_load_questions_rejects_expected_answer_for_non_answers(tmp_path: Path) -> None:
    path = _write_question(tmp_path, "risposta_attesa: {risposta: x}", outcome="disambiguazione")
    with pytest.raises(ValueError, match="solo con esito_atteso 'risposta'"):
        evaluate.load_questions(path)


def _questions_file(tmp_path: Path, extra: str = "") -> Path:
    path = tmp_path / "q.yaml"
    path.write_text(
        "domande:\n"
        f"  - {{id: a, domanda: x, categoria: c, esito_atteso: risposta, sezioni: ['1']{extra}}}\n"
        "  - {id: b, domanda: y, categoria: c, esito_atteso: fallback}\n",
        encoding="utf-8",
    )
    return path


def test_load_questions_merges_the_reference_file_next_to_the_set(tmp_path: Path) -> None:
    path = _questions_file(tmp_path)
    (tmp_path / evaluate.REFERENCE_FILE).write_text(
        "risposte:\n  a: {risposta: ok, non_deve: [x]}\n", encoding="utf-8"
    )
    _, questions = evaluate.load_questions(path)
    by_id = {q.id: q for q in questions}
    assert by_id["a"].risposta_attesa == {"risposta": "ok", "non_deve": ["x"]} and by_id["b"].risposta_attesa is None


def test_load_questions_reference_file_is_validated_like_inline_references(tmp_path: Path) -> None:
    path = _questions_file(tmp_path)
    reference = tmp_path / evaluate.REFERENCE_FILE
    reference.write_text("risposte:\n  b: {risposta: x}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="solo con esito_atteso 'risposta'"):
        evaluate.load_questions(path)
    reference.write_text("risposte:\n  a: {passo: [x]}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sconosciute"):
        evaluate.load_questions(path)


def test_load_questions_rejects_unknown_ids_and_duplicate_references(tmp_path: Path) -> None:
    reference = tmp_path / evaluate.REFERENCE_FILE
    reference.write_text("risposte:\n  zzz: {risposta: x}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non presenti"):
        evaluate.load_questions(_questions_file(tmp_path))
    reference.write_text("risposte:\n  a: {risposta: x}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sia in questions.yaml sia in"):
        evaluate.load_questions(_questions_file(tmp_path, ", risposta_attesa: {risposta: y}"))


def test_project_reference_file_covers_known_questions() -> None:
    _, questions = evaluate.load_questions(Path(evaluate.REPO_ROOT) / "eval" / "questions.yaml")
    with_reference = {q.id for q in questions if q.risposta_attesa}
    assert {"q04", "q08", "q30", "q01", "q15"} <= with_reference
    for q in questions:
        if q.risposta_attesa:
            assert q.esito_atteso == "risposta" and q.id in with_reference


def test_project_question_set_is_valid() -> None:
    version, questions = evaluate.load_questions(Path(evaluate.REPO_ROOT) / "eval" / "questions.yaml")
    assert version >= 1
    assert len(questions) >= 50
    assert {q.esito_atteso for q in questions} == set(evaluate.EXPECTED_OUTCOMES)


def test_answer_correct_requires_a_relevant_citation_for_answers() -> None:
    base = {"esito_finale_ok": True, "esito_finale": "risposta", "ha_obiettivi": True}
    assert evaluate.answer_correct({**base, "citazione_pertinente": True})
    assert not evaluate.answer_correct({**base, "citazione_pertinente": False})
    assert evaluate.answer_correct({"esito_finale_ok": True, "esito_finale": "fallback", "ha_obiettivi": False})
    assert not evaluate.answer_correct({"esito_finale_ok": False, "esito_finale": "risposta", "ha_obiettivi": True})
