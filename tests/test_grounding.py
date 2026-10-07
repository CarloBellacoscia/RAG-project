from app.core.config import get_settings
from app.core.generation.grounding import (
    extract_fig_refs,
    resolve_fig_image_id,
    semantic_similarity_note,
)
from app.core.retrieval.hybrid_retrieval import RetrievedChunk


def _chunk_with_image_description(description: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c1", text="...", score=1.0, metadata={"images": [{"image_id": "img1", "description": description}]}
    )


def test_resolve_fig_image_id_matches_concatenated_captions() -> None:
    chunk = _chunk_with_image_description("Figura 1 – Tasto AP. COPERCHIO Figura 2 – Inserire il rotolo")
    assert resolve_fig_image_id(1, chunk) == "img1"
    assert resolve_fig_image_id(2, chunk) == "img1"
    assert resolve_fig_image_id(3, chunk) is None


def test_resolve_fig_image_id_falls_back_to_generic_pattern() -> None:
    # Caso più comune: la didascalia è la riga di prossimità del manuale con "(vedi fig.N)".
    chunk = _chunk_with_image_description("1) premere il tasto di apertura coperchio(vedi fig.1).")
    assert resolve_fig_image_id(1, chunk) == "img1"
    assert resolve_fig_image_id(2, chunk) is None


def test_extract_fig_refs_finds_all_numbers_in_text() -> None:
    assert extract_fig_refs("Premi il tasto (vedi fig.1), poi rimuovi il rotolo (vedi fig.2).") == {1, 2}
    assert extract_fig_refs("Nessun riferimento a figure qui.") == set()


def test_semantic_similarity_note_skips_short_texts_and_missing_sources() -> None:
    chunk = RetrievedChunk(chunk_id="c1", text="Premere il tasto [CL].", score=1.0, metadata={})
    assert semantic_similarity_note("Premi [CL].", [chunk], get_settings()) is None
    assert semantic_similarity_note("Un testo abbastanza lungo da essere confrontato con le fonti.", [], get_settings()) is None


def test_semantic_similarity_note_flags_unrelated_step() -> None:
    chunk = RetrievedChunk(
        chunk_id="c1",
        text="Per sostituire il rotolo aprire il coperchio della stampante\ne inserire il nuovo rotolo di carta termica.",
        score=1.0,
        metadata={},
    )
    related = "Apri il coperchio della stampante e inserisci il nuovo rotolo di carta termica."
    unrelated = "La memoria fiscale registra i totali giornalieri e non può essere cancellata dall'operatore."
    assert semantic_similarity_note(related, [chunk], get_settings()) is None
    assert semantic_similarity_note(unrelated, [chunk], get_settings()) is not None
