from app.core.generation.prohibitions import (
    find_prohibitions,
    violated_prohibitions,
    violates,
)

DATA_ORA = (
    "NOTA IMPORTANTE: la seguente procedura può essere utilizzata esclusivamente\n"
    "per il cambio dell’ORA. Non modificare la DATA; contattare il centro assistenza se la\n"
    "data non fosse corretta."
)
MMC = (
    "• Non rimuovere la MMC durante il trasferimento dei dati o a dispositivo acceso\n"
    "• Non utilizzare la MMC se l’alimentazione di PRINT! F è insufficiente\n"
    "• Non forzare l’introduzione (e l’estrazione) della MMC nel connettore\n"
)


def test_finds_only_unconditional_imperative_prohibitions() -> None:
    assert [p.text for p in find_prohibitions(DATA_ORA)] == ["Non modificare la DATA"]
    # "durante" e "se" rendono il divieto condizionato: non si controlla.
    assert [p.object_word for p in find_prohibitions(MMC)] == ["introduzione"]


def test_a_description_is_not_a_prohibition() -> None:
    assert find_prohibitions("Il totale è programmato per non accettare il resto.") == []


def test_explaining_how_to_do_the_forbidden_action_violates_it() -> None:
    # Risposta reale del 7B alla domanda "Posso cambiare da solo la data della cassa?" (q30).
    answer = "La procedura per modificare la data della cassa richiede l'accesso al menu PRG (4 + CHIAVE)."
    assert [p.text for p in violated_prohibitions(answer, [DATA_ORA])] == ["Non modificare la DATA"]
    assert violated_prohibitions("Per cambiare la data entra in PRG.", [DATA_ORA])


def test_reporting_the_prohibition_does_not_violate_it() -> None:
    prohibition = find_prohibitions(DATA_ORA)[0]
    for text in (
        "No: il manuale dice di non modificare la DATA e di contattare il centro assistenza.",
        "No, non puoi modificare la data da solo.",
        "La procedura serve solo per il cambio dell'ORA: la DATA non va modificata.",
        "Modifica l'ora; la data resta invariata.",
        "Inserisci l'ora corrente e premi [CONTANTI].",
    ):
        assert not violates(text, prohibition), text


def test_the_whole_sentence_is_kept_for_the_model() -> None:
    [prohibition] = find_prohibitions(DATA_ORA)
    assert prohibition.sentence == (
        "Non modificare la DATA; contattare il centro assistenza se la data non fosse corretta."
    )
    [forzare] = find_prohibitions(MMC)
    assert forzare.sentence == "Non forzare l’introduzione (e l’estrazione) della MMC nel connettore"


def test_format_chunks_lists_the_prohibitions_of_a_fragment() -> None:
    from app.core.generation.prompt import format_chunks
    from app.core.retrieval.hybrid_retrieval import RetrievedChunk

    chunk = RetrievedChunk(chunk_id="c1", text=DATA_ORA, score=1.0, metadata={"section_path": "3.11 DATA/ORA"})
    assert "Divieti: Non modificare la DATA; contattare il centro assistenza" in format_chunks([chunk])
