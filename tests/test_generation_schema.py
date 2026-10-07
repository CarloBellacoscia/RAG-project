import pytest
from pydantic import ValidationError

from app.core.generation.schema import (
    Citation,
    FallbackSuggestion,
    ImageReference,
    RagAnswer,
    RagAnswerDraft,
    RetrievedChunkScore,
    SourcedText,
    Step,
)

CITATION = Citation(
    document="printf-manuale.pdf",
    page=11,
    section_title="2.1 SOSTITUZIONE DEL ROTOLO SCONTRINO",
    page_link="/api/documents/printf#page=11",
)


def test_rag_answer_validates_with_steps_citations_and_images() -> None:
    image = ImageReference(
        image_id="printf_p11_0", document="printf-manuale.pdf", page=11, bbox=(0.0, 0.0, 100.0, 100.0), description="Vano rotolo"
    )
    answer = RagAnswer(
        answer_text="1. Apri il coperchio.",
        form="procedura",
        steps=[Step(order=1, instruction="Apri il coperchio.", citations=[CITATION], images=[image])],
        citations=[CITATION],
        images=[image],
        retrieved_chunks=[RetrievedChunkScore(chunk_id="abc123", score=0.9)],
        confidence=0.9,
    )
    assert answer.steps[0].citations[0].page == 11
    assert answer.fallback is None


def test_step_without_citations_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Step(order=1, instruction="Apri il coperchio.", citations=[])


def test_rag_answer_validates_with_fallback_only() -> None:
    answer = RagAnswer(
        answer_text="Quale modello?",
        fallback=FallbackSuggestion(related_faqs=["2.1 Sostituzione del rotolo"], clarification_question="Quale modello?"),
        retrieved_chunks=[],
        confidence=0.0,
    )
    assert answer.steps == []
    assert answer.fallback.clarification_question == "Quale modello?"


def test_sourced_text_requires_at_least_one_source() -> None:
    with pytest.raises(ValidationError):
        SourcedText(text="Premi [CL].", sources=[])


def test_draft_blocks_are_in_reading_order() -> None:
    draft = RagAnswerDraft(
        intro=SourcedText(text="intro", sources=["S1"]),
        steps=[SourcedText(text="a", sources=["S1"]), SourcedText(text="b", sources=["S2"])],
        closing=SourcedText(text="fine", sources=["S2"]),
    )
    assert [(kind, order, block.text) for kind, order, block in draft.blocks()] == [
        ("intro", 0, "intro"),
        ("step", 1, "a"),
        ("step", 2, "b"),
        ("closing", 0, "fine"),
    ]


def test_checked_blocks_add_the_warnings_after_the_answer_blocks() -> None:
    draft = RagAnswerDraft(
        steps=[SourcedText(text="a", sources=["S1"])],
        warnings=[SourcedText(text="Non rimuovere la MMC", sources=["S1"]), SourcedText(text="Solo il tecnico", sources=["S2"])],
    )
    assert [(kind, order, block.text) for kind, order, block in draft.checked_blocks()] == [
        ("step", 1, "a"),
        ("warning", 1, "Non rimuovere la MMC"),
        ("warning", 2, "Solo il tecnico"),
    ]
    assert RagAnswerDraft().warnings == []
