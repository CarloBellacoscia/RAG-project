import json

import pytest

import app.core.generation.ollama_client as ollama_client_module
from app.core.generation.ollama_client import (
    UngroundedAnswerError,
    clean_text,
    draft_json_schema,
    generate_answer,
    is_true_absent_fallback,
    strip_form_label,
)
from app.core.generation.prompt import format_chunks
from app.core.generation.schema import FallbackSuggestion, RagAnswerDraft, SourcedText
from app.core.retrieval.hybrid_retrieval import RetrievedChunk

ROTOLO = RetrievedChunk(
    chunk_id="c1",
    text="1) premere il tasto di apertura coperchio (vedi fig.1).\n2) Premere il tasto [CL].",
    score=1.0,
    metadata={"doc_id": "printf", "page_start": 11, "section_path": "2.1 SOSTITUZIONE DEL ROTOLO SCONTRINO"},
)


def test_strip_form_label_removes_prefix_with_colon() -> None:
    assert strip_form_label("PROCEDURA: Premi il tasto di apertura.") == "Premi il tasto di apertura."


def test_strip_form_label_removes_bare_label() -> None:
    # Osservato su una domanda reale: il testo era la sola etichetta.
    assert strip_form_label("PROCEDURA").strip() == ""
    assert strip_form_label("Spiegazione\n").strip() == ""


def test_strip_form_label_leaves_the_word_inside_a_sentence() -> None:
    testo = "La procedura va eseguita a cassa accesa."
    assert strip_form_label(testo) == testo


def test_clean_text_removes_leaked_source_ids_and_numbering() -> None:
    assert clean_text("2. Premi [CL] (S1).") == "Premi [CL]."
    assert clean_text("Come nel frammento S2 premi [CL].") == "Come premi [CL]."
    # "PS2" (connettore della tastiera) non è un id di frammento.
    assert clean_text("Collega la tastiera PS2.") == "Collega la tastiera PS2."


def test_is_true_absent_fallback_requires_no_steps() -> None:
    fallback = FallbackSuggestion(related_faqs=[], clarification_question="Quale operazione?")
    assert is_true_absent_fallback(RagAnswerDraft(steps=[], fallback=fallback)) is True
    # Ramo PARZIALE: il modello risponde e compila anche il fallback per cautela.
    partial = RagAnswerDraft(steps=[SourcedText(text="Il manuale non lo indica.", sources=["S1"])], fallback=fallback)
    assert is_true_absent_fallback(partial) is False


def test_draft_json_schema_limits_sources_to_context_ids() -> None:
    schema = draft_json_schema(["S1", "S2"])
    sources = schema["$defs"]["SourcedText"]["properties"]["sources"]
    assert sources["items"]["enum"] == ["S1", "S2"]
    assert sources["minItems"] == 1


def test_format_chunks_labels_fragments_with_ids_and_no_page() -> None:
    formatted = format_chunks([ROTOLO, ROTOLO])
    assert formatted.startswith("id: S1 | section_title: 2.1 SOSTITUZIONE DEL ROTOLO SCONTRINO")
    assert "id: S2 |" in formatted
    assert "page:" not in formatted


class _FakeStreamChunk(dict):
    def __init__(self, content: str) -> None:
        super().__init__(message={"content": content})


class _FakeOllamaClient:
    """Ollama finto: restituisce le risposte date, una per chiamata, e registra i messaggi."""

    def __init__(self, bodies: list[str], calls: list) -> None:
        self._bodies = bodies
        self._calls = calls

    def chat(self, **kwargs):
        self._calls.append(kwargs)
        return [_FakeStreamChunk(self._bodies[len(self._calls) - 1])]


def _install_fake(monkeypatch, bodies: list[dict]) -> list:
    calls: list = []
    monkeypatch.setattr(
        ollama_client_module.ollama,
        "Client",
        lambda host, timeout=None: _FakeOllamaClient([json.dumps(b) for b in bodies], calls),
    )
    return calls


def _answer(*steps: tuple[str, list[str]]) -> dict:
    return {"form": "procedura", "steps": [{"text": t, "sources": s} for t, s in steps]}


def test_generate_answer_accepts_grounded_steps_without_retry(monkeypatch) -> None:
    calls = _install_fake(monkeypatch, [_answer(("Premi il tasto di apertura coperchio (vedi fig.1).", ["S1"]), ("Premi [CL].", ["S1"]))])

    draft, _ttft = generate_answer("Come cambio il rotolo?", [ROTOLO], max_retries=2)

    assert len(calls) == 1
    assert [s.sources for s in draft.steps] == [["S1"], ["S1"]]


def test_generate_answer_retries_with_feedback_on_unsupported_key(monkeypatch) -> None:
    calls = _install_fake(
        monkeypatch,
        [_answer(("Premi [SUBTOTALE].", ["S1"])), _answer(("Premi [CL].", ["S1"]))],
    )

    draft, _ttft = generate_answer("Come cambio il rotolo?", [ROTOLO], max_retries=2)

    assert len(calls) == 2
    feedback = calls[1]["messages"][-1]["content"]
    assert "tasto subtotale" in feedback and "S1" in feedback
    assert draft.steps[0].text == "Premi [CL]."


def test_generate_answer_raises_ungrounded_after_all_retries(monkeypatch) -> None:
    calls = _install_fake(monkeypatch, [_answer(("Premi [SUBTOTALE].", ["S1"]))] * 3)

    with pytest.raises(UngroundedAnswerError):
        generate_answer("Come cambio il rotolo?", [ROTOLO], max_retries=2)
    assert len(calls) == 3


def test_generate_answer_rejects_unknown_source_id(monkeypatch) -> None:
    _install_fake(monkeypatch, [_answer(("Premi [CL].", ["S9"]))] * 2)

    with pytest.raises(ValueError, match="S9") as info:
        generate_answer("Come cambio il rotolo?", [ROTOLO], max_retries=1)
    assert not isinstance(info.value, UngroundedAnswerError)


def test_generate_answer_accepts_model_fallback(monkeypatch) -> None:
    body = {"form": "spiegazione", "steps": [], "fallback": {"related_faqs": [], "clarification_question": "Quale modello?"}}
    _install_fake(monkeypatch, [body])

    draft, _ttft = generate_answer("Come collego il POS?", [ROTOLO])

    assert is_true_absent_fallback(draft)


DATA_ORA = RetrievedChunk(
    chunk_id="c2",
    text="per il cambio dell’ORA. Non modificare la DATA; contattare il centro assistenza.\nPremere [CONTANTI].",
    score=1.0,
    metadata={"doc_id": "printf", "page_start": 23, "section_path": "3.11 DATA/ORA"},
)


def test_generate_answer_retries_when_a_step_contradicts_a_prohibition(monkeypatch) -> None:
    calls = _install_fake(
        monkeypatch,
        [
            _answer(("Per modificare la data premi [CONTANTI].", ["S1"])),
            _answer(("No: non modificare la DATA, contatta il centro assistenza.", ["S1"])),
        ],
    )

    draft, _ttft = generate_answer("Posso cambiare la data?", [DATA_ORA], max_retries=2)

    assert len(calls) == 2
    assert "Non modificare la DATA" in calls[1]["messages"][-1]["content"]
    assert draft.steps[0].text.startswith("No")


def test_generate_answer_falls_back_when_the_prohibition_is_always_contradicted(monkeypatch) -> None:
    _install_fake(monkeypatch, [_answer(("Per modificare la data premi [CONTANTI].", ["S1"]))] * 3)

    with pytest.raises(UngroundedAnswerError, match="il manuale vieta"):
        generate_answer("Posso cambiare la data?", [DATA_ORA], max_retries=2)


def test_feedback_says_which_fragment_contains_the_missing_key(monkeypatch) -> None:
    # Il tasto è giusto ma il passo cita il frammento sbagliato: il messaggio indica dove si trova.
    intro = RetrievedChunk(chunk_id="c0", text="Capitolo sulla chiusura.", score=1.0, metadata={"section_path": "6 CHIUSURA"})
    calls = _install_fake(
        monkeypatch,
        [_answer(("Premi [CL].", ["S1"])), _answer(("Premi [CL].", ["S2"]))],
    )

    generate_answer("Come cambio il rotolo?", [intro, ROTOLO], max_retries=1)

    assert "tasto cl (si trova in S2)" in calls[1]["messages"][-1]["content"]


_ABSENT = {"form": "spiegazione", "steps": [], "fallback": {"related_faqs": [], "clarification_question": "Quale modello?"}}


def test_generate_answer_rescues_an_absent_fallback_when_retrieval_is_strong(monkeypatch) -> None:
    calls = _install_fake(monkeypatch, [_ABSENT, _answer(("Premi [CL].", ["S1"]))])

    draft, _ttft = generate_answer("Come cambio il rotolo?", [ROTOLO], max_retries=0, rescue_fallback=True)

    assert len(calls) == 2  # il nuovo tentativo non consuma i tentativi di correzione (max_retries=0)
    assert "non rispondono" in calls[1]["messages"][-1]["content"]
    assert draft.steps[0].text == "Premi [CL]."


def test_generate_answer_accepts_the_fallback_if_the_model_insists(monkeypatch) -> None:
    calls = _install_fake(monkeypatch, [_ABSENT, _ABSENT])

    draft, _ttft = generate_answer("Come stampo il codice lotteria?", [ROTOLO], rescue_fallback=True)

    assert len(calls) == 2
    assert is_true_absent_fallback(draft)


def test_generate_answer_does_not_rescue_without_strong_retrieval(monkeypatch) -> None:
    calls = _install_fake(monkeypatch, [_ABSENT])

    draft, _ttft = generate_answer("Come collego il POS?", [ROTOLO])

    assert len(calls) == 1
    assert is_true_absent_fallback(draft)


def test_feedback_for_a_wrong_display_message_quotes_the_closest_one_in_the_manual(monkeypatch) -> None:
    letture = RetrievedChunk(
        chunk_id="c3",
        text="premere [REPARTO] fino a visualizzare;\n--STAMPE/AZZERAM.--\nDGFE integrale\nPremere [CONTANTI].",
        score=1.0,
        metadata={"doc_id": "printf", "page_start": 61, "section_path": "6.3 LETTURE GIORNALE ELETTRONICO DGFE"},
    )
    calls = _install_fake(
        monkeypatch,
        [
            _answer(('Premi [REPARTO] fino a "STAMPE/AZZERAMENTO".', ["S1"])),
            _answer(("Premi [REPARTO] fino a \"--STAMPE/AZZERAM--\".", ["S1"])),
        ],
    )

    draft, _ttft = generate_answer("Come stampo il giornale?", [letture], max_retries=2)

    assert len(calls) == 2
    assert '--STAMPE/AZZERAM.--' in calls[1]["messages"][-1]["content"]
    assert draft.steps[0].sources == ["S1"]


def test_closest_message_finds_the_message_inside_a_long_line() -> None:
    from app.core.generation.ollama_client import closest_message

    text = 'E80: "MEM. FISCALE NON CONNESSA" Indica che la memoria fiscale non è collegata; contattare il centro assistenza.'
    assert closest_message("mem. fiscale non connesa", [text]) == "MEM. FISCALE NON CONNESSA"
    assert closest_message("testina sollevata", [text]) is None


def test_find_problems_checks_the_warnings_like_the_other_blocks() -> None:
    from app.core.generation.ollama_client import find_problems
    from app.core.generation.schema import RagAnswerDraft, SourcedText
    from app.core.retrieval.hybrid_retrieval import RetrievedChunk

    chunk = RetrievedChunk(chunk_id="c1", text="Non rimuovere la MMC durante la stampa. Premere [CL].", metadata={}, score=0.0)
    ok = RagAnswerDraft(
        steps=[SourcedText(text="Premi [CL].", sources=["S1"])],
        warnings=[SourcedText(text="Non rimuovere la MMC durante la stampa.", sources=["S1"])],
    )
    assert find_problems(ok, {"S1": chunk}, "come stampo") == ([], None)

    invented = ok.model_copy(update={"warnings": [SourcedText(text="Premere [ANNULLO] prima.", sources=["S1"])]})
    problems, kind = find_problems(invented, {"S1": chunk}, "come stampo")
    assert kind == "grounding" and problems[0].startswith("avvertenza 1:")


def test_clean_text_removes_the_leaked_schema_word_and_the_prohibition_label() -> None:
    from app.core.generation.ollama_client import clean_text

    assert clean_text("Riavviare il sistema. (sources: S2)") == "Riavviare il sistema."
    assert clean_text("Divieti: Non modificare la DATA.") == "Non modificare la DATA."
