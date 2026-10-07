"""Schemi Pydantic della risposta.

- `RagAnswerDraft`/`SourcedText`: ciò che genera il modello (`format=` di Ollama); ogni blocco indica in `sources` gli
  id dei frammenti. Le docstring di questi modelli e di `FallbackSuggestion` finiscono nello schema mandato al modello.
- `RagAnswer`/`Step`/`Citation`/`ImageReference`: la risposta dell'API, costruita dal codice. Documento, pagina e link
  di una citazione non li scrive mai il modello: derivano dal frammento citato. `page` è sempre la pagina stampata.
"""
from typing import Literal

from pydantic import BaseModel, Field

AnswerForm = Literal["procedura", "spiegazione"]
StepKind = Literal["intro", "step", "closing"]
ConfidenceLevel = Literal["alta", "media", "bassa"]
FallbackReason = Literal[
    "no_results", "disambiguation", "low_confidence", "generation_failed", "ungrounded", "model_fallback"
]


class FallbackSuggestion(BaseModel):
    """Fallback strutturato quando non si può rispondere con sufficiente confidenza.

    `reason`: perché il sistema non ha risposto, per il pannello "Perché questa risposta?".
    """

    related_faqs: list[str]
    clarification_question: str | None = None
    reason: FallbackReason | None = None


# --- Schema draft: quello che l'LLM produce --------------------------------------


class SourcedText(BaseModel):
    """Un blocco di testo della risposta con gli id dei frammenti da cui è tratto."""

    text: str
    sources: list[str] = Field(min_length=1)


class RagAnswerDraft(BaseModel):
    """Risposta generata da Ollama, prima della risoluzione di citazioni e immagini.

    `form`: "procedura" (passi da eseguire in ordine) o "spiegazione" (paragrafi).
    `steps` vuoto con `fallback` valorizzato: il modello dichiara che i frammenti non
    rispondono alla domanda.
    """

    form: AnswerForm = "procedura"
    intro: SourcedText | None = None
    steps: list[SourcedText] = []
    closing: SourcedText | None = None
    warnings: list[SourcedText] = Field(
        default=[],
        description="Condizioni dei frammenti che incidono sulla validità o sulla liceità dell'operazione (chi può eseguirla, obblighi e divieti di legge, condizioni obbligatorie), una per voce; vuota se non ce ne sono",
    )
    image_ids: list[str] = []
    fallback: FallbackSuggestion | None = None

    def blocks(self) -> list[tuple[StepKind, int, SourcedText]]:
        """Blocchi in ordine di lettura: (ruolo, numero del passo o 0, blocco)."""
        blocks: list[tuple[StepKind, int, SourcedText]] = []
        if self.intro is not None:
            blocks.append(("intro", 0, self.intro))
        blocks.extend(("step", i, step) for i, step in enumerate(self.steps, start=1))
        if self.closing is not None:
            blocks.append(("closing", 0, self.closing))
        return blocks

    def checked_blocks(self) -> list[tuple[str, int, SourcedText]]:
        """Tutti i testi da validare: i blocchi della risposta e le avvertenze (ruolo `warning`, numerate da 1)."""
        return [*self.blocks(), *(("warning", i, w) for i, w in enumerate(self.warnings, start=1))]


# --- Schema finale: quello restituito dall'orchestratore ------------------------


class ImageReference(BaseModel):
    """Un'immagine del manuale con la sua provenienza: pagina stampata, riquadro in coordinate PDF, link alla pagina."""

    image_id: str
    document: str
    page: int
    bbox: tuple[float, float, float, float]
    description: str | None = None
    page_link: str | None = None


class Citation(BaseModel):
    """Fonte di un passo: manuale, pagina stampata (e ultima pagina se il frammento prosegue), sezione, link al PDF.

    Il link usa la numerazione del visualizzatore, di uno più alta perché la copertina non è numerata.
    """

    document: str
    page: int
    page_end: int | None = None
    section_title: str
    page_link: str


class ComplianceNotice(BaseModel):
    """Avvertenza mostrata con la risposta: nota fiscale del documento (`fiscale`, senza citazione) o frase del manuale
    (`manuale`) da `app/config/documents.yaml`, oppure avvertenza scritta dal modello dai frammenti citati (`modello`).
    """

    kind: Literal["fiscale", "manuale", "modello"]
    text: str
    citation: Citation | None = None


class Step(BaseModel):
    """Un blocco della risposta con almeno una citazione: passo numerato (`order` da 1) oppure intro/closing (`order` 0).

    `grounding_notes`: avvisi non bloccanti mostrati nel pannello "Perché".
    """

    kind: StepKind = "step"
    order: int
    instruction: str
    citations: list[Citation] = Field(min_length=1)
    images: list[ImageReference] = []
    grounding_notes: list[str] = []


class RetrievedChunkScore(BaseModel):
    """Un chunk recuperato per la query, con il suo punteggio di reranking."""

    chunk_id: str
    score: float


class ChunkDetail(BaseModel):
    """Dettaglio di un chunk indicizzato (`GET /api/chunks/{chunk_id}` e pannello "Perché"), con le pagine stampate."""

    chunk_id: str
    document: str
    doc_version: str
    chunk_type: str
    section_title: str
    page_start: int
    page_end: int
    page_link: str | None = None
    text: str
    compliance_warning: str | None = None
    ocr_low_confidence: bool = False
    images: list[ImageReference] = []


class QueryTiming(BaseModel):
    """Tempi di fase di una richiesta, in secondi. Le fasi non raggiunte restano `None`."""

    retrieval_seconds: float
    rerank_seconds: float | None = None
    generation_ttft_seconds: float | None = None
    generation_seconds: float | None = None
    e2e_seconds: float = 0.0


class RagAnswer(BaseModel):
    """Risposta completa: blocchi con citazioni, testo unico (`answer_text`), immagini, avvertenze, fallback e confidenza.

    `confidence` è il punteggio di rerank del miglior frammento citato (0 nel fallback); `confidence_level` lo traduce
    in alta/media/bassa.
    """

    answer_text: str
    form: AnswerForm | None = None
    steps: list[Step] = []
    citations: list[Citation] = []
    images: list[ImageReference] = []
    compliance_warning: str | None = None
    compliance_notes: list[ComplianceNotice] = []
    query_notes: list[str] = []
    fallback: FallbackSuggestion | None = None
    retrieved_chunks: list[RetrievedChunkScore]
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_level: ConfidenceLevel | None = None
    confidence_reason: str | None = None
    timing: QueryTiming | None = None
