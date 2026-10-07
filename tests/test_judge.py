"""Test di `scripts/judge.py` e `scripts/judge_llm.py`/`judge_prompts.py`: due punteggi 0-2, aggregazione, orchestrazione
(giudice finto, senza Ollama)."""
import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load(name: str, filename: str):
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


judge = _load("rag_judge_script", "judge.py")
prompts = judge.prompts
judge_llm = sys.modules["judge_llm"]  # importato da judge.py con il nome reale


def _chunk(sid: str, section: str, page: int, text: str = "testo") -> dict:
    return {"id": sid, "chunk_id": f"c-{sid}", "sezione": section, "tipo": "procedure", "pagina_da": page, "pagina_a": page, "punteggio": 0.9, "testo": text}


def _result(**over) -> dict:
    base = {
        "id": "q04",
        "domanda": "Come si fa la chiusura fiscale giornaliera?",
        "categoria": "procedura",
        "esito_atteso": "risposta",
        "esito_finale": "risposta",
        "affidabilita": "alta",
        "contesto_chunk": [_chunk("S1", "6.1 CHIUSURA FISCALE GIORNALIERA", 59, "Premere 3 [CHIAVE]"), _chunk("S2", "6 CHIUSURA FISCALE", 58)],
        "passi": [
            {"tipo": "intro", "n": 0, "testo": "Per chiudere la giornata:", "fonti": ["6.1 CHIUSURA FISCALE GIORNALIERA (p.59)"]},
            {"tipo": "step", "n": 1, "testo": "Premi 3 [CHIAVE].", "fonti": ["6.1 CHIUSURA FISCALE GIORNALIERA (p.59)"]},
            {"tipo": "step", "n": 2, "testo": "Premi [CONTANTI].", "fonti": ["6 CHIUSURA FISCALE (p.58)"]},
        ],
    }
    return {**base, **over}


GROUNDING_JUDGMENT = {"non_sostenute": ["il tasto [X]", " "], "motivazione": " quasi tutto nei frammenti ", "punteggio": 1}
TRUTH_JUDGMENT = {"mancanti": ["la conferma SI"], "errori": [], "motivazione": "manca la conferma", "punteggio": 1}
EXPECTED = {
    "risposta": "1. Premere 3 [CHIAVE].\n2. Premere [CONTANTI].\n3. Scegliere SI.\n\nConservare lo scontrino.\n",
    "non_deve": ["azzerare i periodici"],
}


# --- normalizzazione dei giudizi -----------------------------------------------------------------


def test_grounding_metrics_keeps_the_score_and_cleans_the_lists() -> None:
    assert judge.grounding_metrics(GROUNDING_JUDGMENT) == {
        "punteggio": 1,
        "non_sostenute": ["il tasto [X]"],
        "motivazione": "quasi tutto nei frammenti",
    }


def test_truth_metrics_keeps_the_score_and_cleans_the_lists() -> None:
    m = judge.truth_metrics({**TRUTH_JUDGMENT, "errori": None})
    assert m == {"punteggio": 1, "mancanti": ["la conferma SI"], "errori": [], "motivazione": "manca la conferma"}


@pytest.mark.parametrize("bad", [None, 3, -1, 1.5, "2", True])
def test_a_missing_or_out_of_scale_score_is_not_interpretable(bad) -> None:
    with pytest.raises(ValueError, match="punteggio"):
        judge.grounding_metrics({"non_sostenute": [], "motivazione": "", "punteggio": bad})


def test_a_whole_float_score_is_accepted() -> None:
    assert judge.truth_metrics({"punteggio": 2.0})["punteggio"] == 2


def test_combine_runs_takes_the_most_frequent_score_and_the_cautious_one_on_ties() -> None:
    runs = [
        {"punteggio": 2, "mancanti": [], "motivazione": "a"},
        {"punteggio": 1, "mancanti": ["x"], "motivazione": "b"},
        {"punteggio": 1, "mancanti": ["y"], "motivazione": "c"},
    ]
    combined = judge.combine_runs(runs)
    assert combined["punteggio"] == 1 and combined["mancanti"] == ["x"]  # le liste di un'esecuzione con quel punteggio
    assert combined["punteggi"] == [2, 1, 1] and combined["stabile"] is False
    assert judge.combine_runs([{"punteggio": 2}, {"punteggio": 0}])["punteggio"] == 0
    assert judge.combine_runs([{"punteggio": 2}])["stabile"] is True


def test_judgeable_reasons() -> None:
    assert judge.judgeable(_result()) is None
    assert "nessuna risposta data" in judge.judgeable(_result(esito_finale="fallback"))
    assert "nessun contenuto" in judge.judgeable(_result(esito_atteso="fallback"))
    assert judge.judgeable(_result(passi=[])) is not None


# --- prompt e schemi -----------------------------------------------------------------------------


def test_grounding_prompt_shows_labelled_sources_and_hides_claimed_citations() -> None:
    text = prompts.grounding_user_prompt(_result())
    assert "[S1] sezione: 6.1 CHIUSURA FISCALE GIORNALIERA (p.59)" in text and "(p.59)\nPremere" in text
    assert "B2 (passo 1): Premi 3 [CHIAVE]." in text and "B1 (introduzione)" in text
    assert "fonti" not in text.lower().split("risposta dell'assistente")[1]
    assert "RISPOSTA ATTESA" not in text  # il giudice di grounding non vede il riferimento


def test_truth_prompt_shows_the_expected_answer_in_order_and_no_chunks() -> None:
    text = prompts.truth_user_prompt(_result(), EXPECTED, "nota del curatore")
    assert "RISPOSTA ATTESA:\n1. Premere 3 [CHIAVE].\n2. Premere [CONTANTI].\n3. Scegliere SI.\n\nConservare lo scontrino.\n\n" in text
    assert "Da non dire:\n- azzerare i periodici" in text
    assert "Note: nota del curatore" in text and "B3 (passo 2): Premi [CONTANTI]." in text
    assert "FRAMMENTI" not in text and "[S1] sezione" not in text  # il giudice di verità non vede i frammenti


def test_truth_prompt_leaves_out_the_parts_the_reference_does_not_have() -> None:
    text = prompts.truth_user_prompt(_result(), {"risposta": "Solo testo."})
    assert "RISPOSTA ATTESA:\nSolo testo.\n\nRISPOSTA DELL'ASSISTENTE" in text
    assert "Da non dire" not in text and "Note" not in text


def test_schemas_put_the_lists_and_the_reasoning_before_the_score() -> None:
    for schema in (prompts.GROUNDING_SCHEMA, prompts.TRUTH_SCHEMA):
        keys = list(schema["properties"])
        assert keys[-1] == "punteggio" and keys.index("motivazione") == len(keys) - 2
        assert schema["properties"]["punteggio"]["enum"] == [0, 1, 2]


def test_strict_schema_closes_every_object_without_touching_the_original() -> None:
    strict = judge_llm.strict_schema(prompts.GROUNDING_SCHEMA)
    assert strict["additionalProperties"] is False
    assert "additionalProperties" not in prompts.GROUNDING_SCHEMA
    assert judge_llm.strict_schema(prompts.TRUTH_SCHEMA)["additionalProperties"] is False


# --- orchestrazione con un giudice finto ---------------------------------------------------------


class FakeJudge:
    """Giudice finto: restituisce i giudizi preparati, uno per chiamata (l'ultimo si ripete)."""

    name = "fake:1"

    def __init__(self, grounding=None, truth=None, error: Exception | None = None) -> None:
        self.grounding = grounding if isinstance(grounding, list) else [grounding or GROUNDING_JUDGMENT]
        self.truth = truth if isinstance(truth, list) else [truth or TRUTH_JUDGMENT]
        self.error = error
        self.calls: list[str] = []
        self.prompts: list[str] = []

    def check_available(self) -> None:
        pass

    def complete_json(self, system, user, schema, max_tokens=None):
        if self.error:
            raise self.error
        self.prompts.append(user)
        name = "verita" if system == prompts.TRUTH_SYSTEM else "grounding"
        self.calls.append(name)
        pool = self.truth if name == "verita" else self.grounding
        return copy.deepcopy(pool[min(self.calls.count(name) - 1, len(pool) - 1)])


def test_judge_question_makes_one_call_per_judgment() -> None:
    fake = FakeJudge()
    record = judge.judge_question(_result(), EXPECTED, None, fake, True, True, runs=1)
    assert fake.calls == ["grounding", "verita"]
    assert record["grounding"]["punteggio"] == 1 and record["verita"]["punteggio"] == 1
    assert record["errori"] == {} and record["stabile"] is True and set(record["grezzo"]) == {"grounding", "verita"}


def test_judge_question_repeats_runs_and_flags_unstable_judgments() -> None:
    fake = FakeJudge(truth=[TRUTH_JUDGMENT, {**TRUTH_JUDGMENT, "punteggio": 0}, TRUTH_JUDGMENT])
    record = judge.judge_question(_result(), EXPECTED, None, fake, False, True, runs=3)
    assert fake.calls == ["verita"] * 3
    assert record["verita"]["punteggio"] == 1 and record["verita"]["punteggi"] == [1, 0, 1] and record["stabile"] is False


def test_judge_question_reports_missing_inputs_without_calling_the_judge() -> None:
    fake = FakeJudge()
    record = judge.judge_question(_result(contesto_chunk=None), None, None, fake, True, True, runs=1)
    assert fake.calls == []
    assert "contesto_chunk" in record["errori"]["grounding"] and "risposta_attesa" in record["errori"]["verita"]


def test_judge_question_records_judge_errors_and_keeps_going() -> None:
    record = judge.judge_question(_result(), EXPECTED, None, FakeJudge(error=judge_llm.JudgeError("prompt troncato")), True, True, runs=1)
    assert record["grounding"] is None and record["verita"] is None
    assert record["errori"] == {"grounding": "prompt troncato", "verita": "prompt troncato"}


def test_an_out_of_scale_score_becomes_a_recorded_error() -> None:
    record = judge.judge_question(_result(), EXPECTED, None, FakeJudge(grounding={"punteggio": 7}), True, False, runs=1)
    assert record["grounding"] is None and "non interpretabile" in record["errori"]["grounding"]


def test_judge_question_skips_missing_answers_but_marks_expected_ones() -> None:
    fake = FakeJudge()
    missed = judge.judge_question(_result(esito_finale="fallback"), EXPECTED, None, fake, True, True, runs=1)
    assert fake.calls == [] and missed["mancata_risposta"] is True and "nessuna risposta" in missed["non_giudicata"]
    no_reference = judge.judge_question(_result(esito_finale="fallback"), None, None, fake, True, True, runs=1)
    assert no_reference["mancata_risposta"] is False


def test_aggregate_and_render() -> None:
    fake = FakeJudge(grounding=[GROUNDING_JUDGMENT, {"non_sostenute": [], "motivazione": "", "punteggio": 2}])
    first = judge.judge_question(_result(), EXPECTED, None, fake, True, True, runs=1)
    second = judge.judge_question(_result(id="q05", categoria="errore", affidabilita="bassa"), EXPECTED, None, fake, True, True, runs=1)
    missed = judge.judge_question(_result(id="q30", esito_finale="fallback"), EXPECTED, None, fake, True, True, runs=1)
    off_topic = judge.judge_question(_result(id="q53", esito_atteso="fallback", esito_finale="fallback"), None, None, fake, True, True, runs=1)
    summary = judge.aggregate([first, second, missed, off_topic])

    g, t = summary["grounding"], summary["verita"]
    assert g["domande_giudicate"] == 2 and g["media"] == 1.5 and g["distribuzione"] == {"0": 0, "1": 1, "2": 1}
    assert g["pieni"] == {"n": 1, "su": 2, "quota": 0.5} and g["con_affermazioni_non_sostenute"]["n"] == 1
    assert t["media"] == 1 and t["con_mancanti"]["n"] == 2 and t["con_errori"]["n"] == 0
    assert t["mancate_risposte"] == ["q30"] and t["media_con_mancate_risposte"] == round(2 / 3, 3)
    assert summary["per_categoria"]["errore"] == {
        "domande": 1, "corrette": {"n": 1, "su": 1, "quota": 1.0}, "attesa_media": 1,
        "attesa_piena": {"n": 0, "su": 1, "quota": 0.0}, "grounding_medio": 2,
    }
    c = summary["corrette"]  # q04: 1 + 1 = 2 (non corretta), q05: 2 + 1 = 3 (corretta)
    assert (c["n"], c["su"], c["non_corrette"]) == (1, 2, ["q04"]) and c["con_mancate_risposte"]["su"] == 3
    assert summary["per_affidabilita"]["alta"]["domande"] == 1

    meta = {"file_giudicato": "x.json", "giudice": "fake:1", "versione_giudice": prompts.JUDGE_VERSION, "runs": 1, "data": "oggi", "avvisi": ["prova"]}
    text = judge.render_markdown(meta, summary, [first, second, missed, off_topic])
    assert "ATTENZIONE: prova" in text and "| q04 | 1 | 1 | no |" in text and "| q05 | 2 | 1 | sì |" in text
    assert "nessuna risposta data" in text
    assert "non nei frammenti: il tasto [X]" in text and "manca: la conferma SI" in text  # sezione "Da rivedere"
    rows = [line for line in text.splitlines() if line.startswith("| q")]
    assert {row.count("|") for row in rows} == {6}  # stesse colonne dell'intestazione


# --- rescore ---------------------------------------------------------------------------------------


def test_rescore_recomputes_metrics_from_the_raw_judgments_without_calling_the_judge() -> None:
    fake = FakeJudge()
    record = judge.judge_question(_result(), EXPECTED, None, fake, True, True, runs=2)
    calls = len(fake.calls)
    again = judge.rescore_record(record, EXPECTED)
    assert len(fake.calls) == calls
    assert again["grounding"] == record["grounding"] and again["verita"] == record["verita"] and again["grezzo"] == record["grezzo"]


def test_rescore_refuses_verdicts_when_the_reference_changed_since_judging() -> None:
    record = judge.judge_question(_result(), EXPECTED, None, FakeJudge(), True, True, runs=1)
    again = judge.rescore_record(record, {**EXPECTED, "risposta": "0. Un altro passo.\n" + EXPECTED["risposta"]})
    assert again["verita"] is None and "riferimento è cambiato" in again["errori"]["verita"]
    assert again["grezzo"]["verita"] == record["grezzo"]["verita"] and again["grounding"] is not None


def _rescore_files(tmp_path: Path, version: str) -> tuple[Path, Path]:
    run = tmp_path / "corsa.json"
    run.write_text(json.dumps({"metadati": {}, "risultati": [_result()]}), encoding="utf-8")
    questions = tmp_path / "q.yaml"
    questions.write_text(
        "domande:\n  - {id: q04, domanda: x, categoria: procedura, esito_atteso: risposta, sezioni: ['6.1'], "
        "risposta_attesa: {risposta: \"1. Premere 3 [CHIAVE].\\n2. Premere [CONTANTI].\\n3. Scegliere SI.\\n\\nConservare lo scontrino.\\n\", "
        "non_deve: ['azzerare i periodici']}}\n",
        encoding="utf-8",
    )
    record = judge.judge_question(_result(), EXPECTED, None, FakeJudge(), True, True, runs=1)
    judged = tmp_path / "corsa.judge-x.json"
    meta = {"file_giudicato": "corsa.json", "giudice": "fake:1", "versione_giudice": version, "runs": 1, "data": "ieri", "avvisi": []}
    judged.write_text(json.dumps({"metadati": meta, "riepilogo": {}, "risultati": [record]}), encoding="utf-8")
    return judged, questions


def test_main_rescore_rewrites_the_judge_file(tmp_path: Path) -> None:
    judged, questions = _rescore_files(tmp_path, prompts.JUDGE_VERSION)
    judge.main([str(judged), "--rescore", "--questions", str(questions)])
    data = json.loads(judged.read_text(encoding="utf-8"))
    assert data["metadati"]["giudizi_grezzi_da_versione"] == prompts.JUDGE_VERSION and "rivalutato" in data["metadati"]
    assert data["risultati"][0]["verita"]["punteggio"] == 1 and (tmp_path / "corsa.judge-x.md").exists()


def test_main_rescore_refuses_raw_judgments_of_the_old_format(tmp_path: Path) -> None:
    judged, questions = _rescore_files(tmp_path, "5")
    with pytest.raises(SystemExit, match="rigiudica"):
        judge.main([str(judged), "--rescore", "--questions", str(questions)])


# --- CLI ---------------------------------------------------------------------------------------


def test_main_dry_run_counts_two_calls_per_question(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    results = tmp_path / "corsa.json"
    results.write_text(
        json.dumps({"metadati": {}, "risultati": [_result(), _result(id="q53", esito_atteso="fallback", esito_finale="fallback")]}),
        encoding="utf-8",
    )
    questions = tmp_path / "q.yaml"
    questions.write_text(
        "domande:\n"
        "  - {id: q04, domanda: x, categoria: procedura, esito_atteso: risposta, sezioni: ['6.1'], risposta_attesa: {risposta: a b c}}\n"
        "  - {id: q53, domanda: y, categoria: fuori_ambito, esito_atteso: fallback}\n",
        encoding="utf-8",
    )
    judge.main([str(results), "--dry-run", "--questions", str(questions), "--runs", "2"])
    out = capsys.readouterr().out
    assert "Giudizi di grounding: 1 · di risposta attesa: 1 · esecuzioni: 2" in out
    assert "Chiamate al giudice: 4" in out


def _two_question_run(tmp_path: Path) -> tuple[Path, Path]:
    run = tmp_path / "corsa.json"
    run.write_text(
        json.dumps({"metadati": {}, "risultati": [_result(), _result(id="q05", domanda="Come stampo la lettura?")]}), encoding="utf-8"
    )
    questions = tmp_path / "q.yaml"
    questions.write_text(
        "domande:\n"
        "  - {id: q04, domanda: x, categoria: procedura, esito_atteso: risposta, sezioni: ['6.1']}\n"
        "  - {id: q05, domanda: y, categoria: procedura, esito_atteso: risposta, sezioni: ['5.1']}\n",
        encoding="utf-8",
    )
    return run, questions


def _patch_local_judge(monkeypatch: pytest.MonkeyPatch, fake: "FakeJudge") -> None:
    class _Local:
        @staticmethod
        def from_settings(settings, model=None, num_ctx=None):
            return fake

    monkeypatch.setattr(judge, "LocalJudge", _Local)


class _InterruptingJudge(FakeJudge):
    def __init__(self, fail_on: str | None = None) -> None:
        super().__init__()
        self.fail_on = fail_on

    def complete_json(self, system, user, schema, max_tokens=None):
        if self.fail_on and self.fail_on in user:
            raise KeyboardInterrupt  # la corsa viene fermata a metà
        return super().complete_json(system, user, schema, max_tokens)


def test_main_resumes_an_interrupted_run_from_the_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run, questions = _two_question_run(tmp_path)
    args = [str(run), "--questions", str(questions), "--skip-truth"]
    stem = "corsa.judge-fake-1-parziale"

    _patch_local_judge(monkeypatch, _InterruptingJudge(fail_on="Come stampo la lettura?"))
    with pytest.raises(KeyboardInterrupt):
        judge.main(args)
    checkpoint = tmp_path / f"{stem}.checkpoint.jsonl"
    lines = checkpoint.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["id"] == "q04"  # intestazione + la prima domanda
    assert not (tmp_path / f"{stem}.json").exists()

    resumed = _InterruptingJudge()
    _patch_local_judge(monkeypatch, resumed)
    judge.main([*args, "--resume"])
    assert len(resumed.prompts) == 1 and "Come stampo la lettura?" in resumed.prompts[0]  # solo la seconda
    data = json.loads((tmp_path / f"{stem}.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in data["risultati"]] == ["q04", "q05"] and all(r["grounding"] for r in data["risultati"])
    assert not checkpoint.exists()


def test_main_refuses_to_resume_a_checkpoint_of_another_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run, questions = _two_question_run(tmp_path)
    args = [str(run), "--questions", str(questions), "--skip-truth"]
    _patch_local_judge(monkeypatch, _InterruptingJudge(fail_on="Come stampo la lettura?"))
    with pytest.raises(KeyboardInterrupt):
        judge.main(args)
    _patch_local_judge(monkeypatch, _InterruptingJudge())
    with pytest.raises(SystemExit, match="altra corsa"):
        judge.main([*args, "--resume", "--runs", "2"])


def test_main_without_resume_starts_over(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run, questions = _two_question_run(tmp_path)
    args = [str(run), "--questions", str(questions), "--skip-truth"]
    _patch_local_judge(monkeypatch, _InterruptingJudge(fail_on="Come stampo la lettura?"))
    with pytest.raises(KeyboardInterrupt):
        judge.main(args)
    fresh = _InterruptingJudge()
    _patch_local_judge(monkeypatch, fresh)
    judge.main(args)
    assert len(fresh.prompts) == 2


def test_main_rejects_retrieval_only_files(tmp_path: Path) -> None:
    results = tmp_path / "corsa.json"
    results.write_text(json.dumps({"metadati": {}, "risultati": [{"id": "q01"}]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="--mode full"):
        judge.main([str(results), "--dry-run"])


# --- judge_llm -----------------------------------------------------------------------------------


def test_cloud_judge_without_the_sdk_explains_how_to_install_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "anthropic", None)  # import anthropic -> ImportError
    with pytest.raises(judge_llm.JudgeError, match="pip install anthropic"):
        judge_llm.CloudJudge().check_available()


def test_local_judge_rejects_truncated_prompts(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Client:
        def __init__(self, **_kwargs) -> None:
            pass

        def chat(self, **_kwargs):
            return {"message": {"content": "{}"}, "prompt_eval_count": 12288}

    monkeypatch.setattr("ollama.Client", _Client)
    with pytest.raises(judge_llm.JudgeError, match="troncato"):
        judge_llm.LocalJudge(model="m", host="h", num_ctx=12288).complete_json("s", "u", {})


def test_local_judge_caps_the_generated_tokens_and_reports_a_runaway_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict] = []

    class _Client:
        def __init__(self, **_kwargs) -> None:
            pass

        def chat(self, **kwargs):
            seen.append(kwargs["options"])
            return {"message": {"content": '{"a": '}, "prompt_eval_count": 100, "done_reason": "length"}

    monkeypatch.setattr("ollama.Client", _Client)
    with pytest.raises(judge_llm.JudgeError, match="interrotta al limite di 3000 token"):
        judge_llm.LocalJudge(model="m", host="h").complete_json("s", "u", {})
    assert len(seen) == 2 and all(o["num_predict"] == 3000 for o in seen)  # un solo nuovo tentativo


def test_local_judge_turns_ollama_errors_into_judge_errors_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    class _Client:
        def __init__(self, **_kwargs) -> None:
            pass

        def chat(self, **_kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise TimeoutError("read timed out")
            return {"message": {"content": '{"ok": true}'}, "prompt_eval_count": 100, "done_reason": "stop"}

    monkeypatch.setattr("ollama.Client", _Client)
    assert judge_llm.LocalJudge(model="m", host="h").complete_json("s", "u", {}) == {"ok": True}
    calls.clear()
    monkeypatch.setattr(_Client, "chat", lambda self, **kw: (_ for _ in ()).throw(ConnectionError("giù")))
    with pytest.raises(judge_llm.JudgeError, match="errore di Ollama.*ConnectionError"):
        judge_llm.LocalJudge(model="m", host="h").complete_json("s", "u", {})


def test_local_judge_retries_invalid_json_then_returns_the_object(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = iter([{"message": {"content": "non json"}, "prompt_eval_count": 100}, {"message": {"content": '{"a": 1}'}, "prompt_eval_count": 100}])

    class _Client:
        def __init__(self, **_kwargs) -> None:
            pass

        def chat(self, **_kwargs):
            return next(replies)

    monkeypatch.setattr("ollama.Client", _Client)
    assert judge_llm.LocalJudge(model="m", host="h").complete_json("s", "u", {}) == {"a": 1}
