from app.core.ingestion.chunking import ChunkType
from app.core.retrieval.hybrid_retrieval import (
    RetrievedChunk,
    _correct_words,
    apply_type_boost,
    needs_disambiguation,
    reciprocal_rank_fusion,
)
from app.core.retrieval.query_preprocessing import (
    expand_query,
    extract_error_code,
    infer_relevant_types,
    strip_error_codes,
    synonym_terms,
)

GROUPS = (
    ("chiusura fiscale", "chiusura giornaliera", "report z", "chiusura cassa"),
    ("rotolo", "bobina"),
)


def test_synonyms_match_a_phrase_or_its_plural_and_add_the_other_terms() -> None:
    assert synonym_terms("come si fa il report Z", GROUPS) == ["chiusura fiscale", "chiusura giornaliera", "chiusura cassa"]
    assert synonym_terms("dove sono le chiusure fiscali?", GROUPS)[0] == "chiusura giornaliera"
    assert synonym_terms("come cambio le bobine", GROUPS) == ["rotolo"]


def test_synonyms_never_match_by_similarity() -> None:
    # Con il confronto approssimato "reso" attivava i sinonimi di "resto" e "sono" quelli di "storno".
    groups = (("resto", "cambio"), ("storno", "annullo"))
    assert synonym_terms("come faccio un reso merce", groups) == []
    assert synonym_terms("sono in cassa", groups) == []


def test_expand_query_keeps_the_question_intact() -> None:
    assert expand_query("come si fa il report Z", GROUPS).startswith("come si fa il report Z ")


def test_real_synonym_file_loads() -> None:
    assert "chiusura fiscale" in synonym_terms("come si fa il report Z")


def test_extract_error_code_matches_pattern() -> None:
    assert extract_error_code("ho l'errore E12 sulla cassa") == "E12"
    assert extract_error_code("nessun codice qui") is None


def test_extract_error_code_accepts_other_models_codes_like_the_chunker() -> None:
    assert extract_error_code("Ho l'errore C12 carta esaurita") == "C12"
    assert extract_error_code("errore e-60") == "E60"
    assert extract_error_code("IVA al 22%, reparto 12") is None


def test_strip_error_codes() -> None:
    assert strip_error_codes("Ho l'errore C12 carta esaurita, cosa faccio?") == "Ho l'errore carta esaurita, cosa faccio?"


def test_infer_relevant_types_error_code() -> None:
    assert infer_relevant_types("errore E12") == {ChunkType.ERROR_CODE, ChunkType.PROCEDURE, ChunkType.GENERAL}


def test_infer_relevant_types_adds_to_the_default_types() -> None:
    # Prima "fiscale" dava il boost solo ai chunk compliance, che nel manuale non esistono.
    types = infer_relevant_types("come si fa la chiusura fiscale")
    assert {ChunkType.COMPLIANCE, ChunkType.PROCEDURE, ChunkType.GENERAL} <= types


def test_infer_relevant_types_configuration_keywords() -> None:
    assert ChunkType.CONFIGURATION in infer_relevant_types("come configurare il wifi")


def test_infer_relevant_types_default_fallback() -> None:
    types = infer_relevant_types("qualcosa di generico senza parole chiave")
    assert ChunkType.PROCEDURE in types
    assert ChunkType.GENERAL in types


def test_reciprocal_rank_fusion_combines_and_does_not_truncate() -> None:
    dense = ["a", "b", "c"]
    sparse = ["c", "d"]
    scores = reciprocal_rank_fusion(dense, sparse, k=60)
    assert set(scores.keys()) == {"a", "b", "c", "d"}
    # "c" appare in entrambe le liste: deve avere score più alto di un chunk in una sola lista
    assert scores["c"] > scores["a"]
    assert scores["c"] > scores["d"]


def test_apply_type_boost_raises_matching_type_without_removing_others() -> None:
    scores = {"a": 0.10, "b": 0.09}
    chunk_types = {"a": "general", "b": "configuration"}
    boosted = apply_type_boost(scores, chunk_types, {ChunkType.CONFIGURATION}, boost=1.5)
    assert set(boosted.keys()) == {"a", "b"}  # nessun candidato rimosso
    assert boosted["b"] > scores["b"]
    assert boosted["a"] == scores["a"]
    # dopo il boost il chunk configuration supera quello general
    assert boosted["b"] > boosted["a"]


def _chunk(chunk_id: str, doc_id: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, text="testo", metadata={"doc_id": doc_id}, score=score)


def test_needs_disambiguation_true_when_scores_comparable() -> None:
    results = [
        _chunk("1", "doc_a", 1.0),
        _chunk("2", "doc_b", 0.95),  # entro il 15% dal top score
    ]
    assert needs_disambiguation(results, margin=0.15) is True


def test_needs_disambiguation_false_when_clear_winner() -> None:
    results = [
        _chunk("1", "doc_a", 1.0),
        _chunk("2", "doc_b", 0.5),  # ben oltre il 15%
    ]
    assert needs_disambiguation(results, margin=0.15) is False


def test_needs_disambiguation_false_when_same_doc() -> None:
    results = [
        _chunk("1", "doc_a", 1.0),
        _chunk("2", "doc_a", 0.99),
    ]
    assert needs_disambiguation(results, margin=0.15) is False


_TYPO_VOCAB = frozenset({"rotolo", "coperchio", "cassa", "display", "inserire"})


def test_correct_words_fixes_real_typo_on_domain_word() -> None:
    assert _correct_words("come cambio il rotoolo di carta", _TYPO_VOCAB) == "come cambio il rotolo di carta"


def test_correct_words_leaves_correctly_spelled_out_of_vocab_word_alone() -> None:
    # "inserisco" non è nel vocabolario (solo l'imperativo "inserire" lo è),
    # ma non deve essere storpiato in un'altra parola solo perché assente:
    # meglio lasciarlo intoccato che introdurre una correzione sbagliata.
    assert _correct_words("come inserisco una mmc", _TYPO_VOCAB) == "come inserisco una mmc"


def test_correct_words_never_touches_short_words_or_digits() -> None:
    assert _correct_words("ho un errore e60", _TYPO_VOCAB) == "ho un errore e60"


def test_correct_words_empty_vocabulary_returns_query_unchanged() -> None:
    assert _correct_words("come cambio il rotoolo", frozenset()) == "come cambio il rotoolo"


def test_correct_words_never_truncates_a_word_into_a_vocabulary_prefix() -> None:
    # "PRINTF" è il nome del prodotto e non compare nel corpus (il manuale
    # scrive "PRINT! F"): senza il divieto di troncatura veniva riscritto in
    # "print" (ratio 90.9, sopra il cutoff) e la query storpiata alimentava
    # retrieval, reranking e prompt.
    vocabulary = frozenset({"print", "stampante", "tastiera"})
    assert _correct_words("quanti tasti ha la tastiera di printf?", vocabulary) == (
        "quanti tasti ha la tastiera di printf?"
    )


def test_correct_words_keeps_punctuation_of_corrected_token() -> None:
    assert _correct_words("cambio il rotoolo, poi chiudo", _TYPO_VOCAB) == "cambio il rotolo, poi chiudo"


def test_expand_query_ignores_short_prepositions() -> None:
    # Con `fuzz.WRatio` i sinonimi scattavano su qualunque frase contenente "di".
    expanded = expand_query("quanti tasti ha la tastiera di printf")
    assert expanded == "quanti tasti ha la tastiera di printf"
