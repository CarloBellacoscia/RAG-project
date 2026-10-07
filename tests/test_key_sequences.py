from app.core.ingestion.key_sequences import (
    KeySequenceResult,
    _passes_lexical_check,
    apply_key_sequence_substitutions,
)


def test_passes_lexical_check_accepts_clean_transcription() -> None:
    source_lines = ["2 0 00 REPARTO 5", "1 1 0 00 REPARTO 2 STOR.", "RESO", "2 0 00 REPARTO 5"]
    reconstructed = "2 -> 0 -> 00 -> REPARTO 5\n1 -> 1 -> 0 -> 00 -> REPARTO 2 -> STOR. RESO\n2 -> 0 -> 00 -> REPARTO 5"
    assert _passes_lexical_check(reconstructed, source_lines, threshold=0.8) is True


def test_passes_lexical_check_rejects_invented_digits() -> None:
    source_lines = ["2 0 00 REPARTO 5"]
    # Il modello inventa cifre mai comparse nel testo nativo della regione.
    reconstructed = "9 -> 9 -> 99 -> REPARTO 5"
    assert _passes_lexical_check(reconstructed, source_lines, threshold=0.8) is False


def test_passes_lexical_check_rejects_partial_transcription() -> None:
    # Lettura corretta ma solo di metà riga: sostituendo, "4 0 00 REPARTO 1"
    # andrebbe perso (bug reale su "4.5 SCONTI").
    source_lines = ["Digitare: 4 0 00 REPARTO 1 5 00 SCONT", "MAG"]
    assert _passes_lexical_check("5 -> 00 -> SCONT MAG", source_lines, threshold=0.8) is False


def test_passes_lexical_check_rejects_empty_output() -> None:
    assert _passes_lexical_check("", ["2 0 00 REPARTO 5"], threshold=0.8) is False


def test_passes_lexical_check_accepts_when_no_numeric_tokens() -> None:
    # Un tasto senza cifre (solo nomi) non ha nulla da verificare numericamente.
    assert _passes_lexical_check("STORNO -> RESO", ["STORNO", "RESO"], threshold=0.8) is True


def _result(source_lines: list[str], reconstructed_text: str, accepted: bool = True) -> KeySequenceResult:
    return KeySequenceResult(page=0, bbox=(0.0, 0.0, 1.0, 1.0), reconstructed_text=reconstructed_text, source_lines=source_lines, accepted=accepted)


def test_apply_substitutions_replaces_matching_lines() -> None:
    page_text = "Digitare:\n2 0 00 REPARTO 5\n1 1 0 00 REPARTO 2 STOR.\nRESO\n2 0 00 REPARTO 5\nA display:\nREPARTO 05"
    result = _result(
        source_lines=["2 0 00 REPARTO 5", "1 1 0 00 REPARTO 2 STOR.", "RESO", "2 0 00 REPARTO 5"],
        reconstructed_text="2 -> 0 -> 00 -> REPARTO 5\n1 -> 1 -> 0 -> 00 -> REPARTO 2 -> STOR. RESO\n2 -> 0 -> 00 -> REPARTO 5",
    )
    new_text = apply_key_sequence_substitutions(page_text, [result])
    assert "->" in new_text
    assert "A display:\nREPARTO 05" in new_text  # contenuto successivo mai toccato
    assert "1 1 0 00 REPARTO 2 STOR." not in new_text  # riga grezza sostituita


def test_apply_substitutions_keeps_digitare_header_merged_in_source_line() -> None:
    page_text = "Es.: sconto di 5,00\nDigitare: 4 0 00 REPARTO 1 5 00 SCONT\nMAG\nIl display visualizza"
    result = _result(
        source_lines=["Digitare: 4 0 00 REPARTO 1 5 00 SCONT", "MAG"],
        reconstructed_text="4 -> 0 -> 00 -> REPARTO 1 -> 5 -> 00 -> SCONT MAG",
    )
    new_text = apply_key_sequence_substitutions(page_text, [result])
    assert "Digitare:\n4 -> 0 -> 00 -> REPARTO 1" in new_text
    assert "Il display visualizza" in new_text


def test_apply_substitutions_noop_when_not_accepted() -> None:
    page_text = "Digitare:\n2 0 00 REPARTO 5"
    result = _result(source_lines=["2 0 00 REPARTO 5"], reconstructed_text="2 -> 0 -> 00 -> REPARTO 5", accepted=False)
    assert apply_key_sequence_substitutions(page_text, [result]) == page_text


def test_apply_substitutions_matches_same_words_on_different_line_breaks() -> None:
    page_text = "Digitare:\n1 6 00 REPARTO 2\n1 0 00 SHIFT %+\nIl display visualizza"
    result = _result(
        source_lines=["1 6 00 REPARTO 2", "1 0 00 SHI", "FT %+"],
        reconstructed_text="1 -> 6 -> 00 -> REPARTO 2 -> 1 -> 0 -> 00 -> SHIFT -> %+",
    )
    result.source_lines[1:] = ["1 0 00 SHIFT", "%+"]  # stesse parole, un a-capo in più
    new_text = apply_key_sequence_substitutions(page_text, [result])
    assert new_text == "Digitare:\n1 -> 6 -> 00 -> REPARTO 2 -> 1 -> 0 -> 00 -> SHIFT -> %+\nIl display visualizza"
    assert result.applied


def test_apply_substitutions_appends_without_deleting_when_block_not_recognised() -> None:
    page_text = "Digitare:\n1 6 00 REPARTO 2 1 0 00\nREPARTO 02 16,00\nSHIFT %+"
    result = _result(
        source_lines=["1 6 00 REPARTO 2 1 0 00", "SHIFT", "%+"],
        reconstructed_text="1 -> 6 -> 00 -> REPARTO 2 -> 1 -> 0 -> 00 -> SHIFT -> %+",
    )
    new_text = apply_key_sequence_substitutions(page_text, [result])
    assert new_text.splitlines()[:3] == ["Digitare:", "1 6 00 REPARTO 2 1 0 00", result.reconstructed_text]
    assert "REPARTO 02 16,00" in new_text and new_text.endswith("SHIFT %+")  # nulla di cancellato
    assert result.applied


def test_apply_substitutions_noop_when_lines_dont_match() -> None:
    page_text = "Digitare:\n2 0 00 REPARTO 5"
    result = _result(source_lines=["riga mai comparsa nel testo"], reconstructed_text="qualcosa")
    assert apply_key_sequence_substitutions(page_text, [result]) == page_text


def test_empty_vision_reads_are_retried_before_giving_up(tmp_path, monkeypatch) -> None:
    import fitz

    from app.core.ingestion import key_sequences

    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "2 0 00")
    pdf = tmp_path / "seq.pdf"
    doc.save(pdf)
    doc.close()
    answers = iter(["", "  ", "2 -> 0 -> 00"])

    class FakeClient:
        def __init__(self, host: str) -> None:
            pass

        def chat(self, **kwargs):
            return {"message": {"content": next(answers)}}

    monkeypatch.setattr(key_sequences.ollama, "Client", FakeClient)
    candidate = key_sequences.KeySequenceCandidate(page=0, bbox=(60.0, 60.0, 200.0, 90.0), source_lines=["2 0 00"])

    assert key_sequences.read_key_sequence(pdf, candidate) == "2 -> 0 -> 00"


def test_a_vision_model_that_stays_empty_returns_empty_after_the_retries(tmp_path, monkeypatch) -> None:
    import fitz

    from app.core.ingestion import key_sequences

    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "2 0 00")
    pdf = tmp_path / "seq.pdf"
    doc.save(pdf)
    doc.close()
    calls = []

    class EmptyClient:
        def __init__(self, host: str) -> None:
            pass

        def chat(self, **kwargs):
            calls.append(1)
            return {"message": {"content": ""}}

    monkeypatch.setattr(key_sequences.ollama, "Client", EmptyClient)
    candidate = key_sequences.KeySequenceCandidate(page=0, bbox=(60.0, 60.0, 200.0, 90.0), source_lines=["2 0 00"])

    assert key_sequences.read_key_sequence(pdf, candidate) == ""
    assert len(calls) == 3
