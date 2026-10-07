"""Orchestratore: domanda dell'utente -> `RagAnswer`.

Retrieval ibrido e lookup esatti, filtro per manuale, disambiguazione, reranking e soglia, selezione del contesto (con i
rimandi interni), generazione con controllo deterministico, costruzione della risposta con citazioni e immagini per
passo. Se la generazione non produce una risposta ancorata ai frammenti l'utente riceve il fallback: il codice non
crea mai citazioni al posto del modello. Avvertenze e livello di affidabilità vengono dai metadati e dai punteggi.
"""
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from app.core.config import Settings, get_settings
from app.core.generation.grounding import (
    _GENERIC_FIG_MENTION_RE,
    extract_fig_refs,
    resolve_fig_image_id,
    semantic_similarity_note,
)
from app.core.generation.ollama_client import (
    RECEIPT_REFERENCE,
    UngroundedAnswerError,
    generate_answer,
    is_true_absent_fallback,
)
from app.core.generation.entities import plain_text
from app.core.generation.prompt import source_ids
from app.core.generation.schema import (
    Citation,
    ComplianceNotice,
    ConfidenceLevel,
    FallbackReason,
    FallbackSuggestion,
    ImageReference,
    QueryTiming,
    RagAnswer,
    RagAnswerDraft,
    RetrievedChunkScore,
    Step,
)
from app.core.ingestion.db import get_document_file
from app.core.observability.metrics import (
    CHUNKS_RETRIEVED,
    E2E_LATENCY,
    FALLBACK_TOTAL,
    GENERATION_LATENCY,
    HIT_AT_K_TOTAL,
    IMAGES_ATTACHED,
    QUERIES_TOTAL,
    RERANK_LATENCY,
    RETRIEVAL_LATENCY,
)
from app.core.observability.tracing import span
from app.core.retrieval.clarification import Clarification, find_clarification
from app.core.retrieval.document_scope import resolve_model_filter, scope_results
from app.core.retrieval.hybrid_retrieval import (
    RetrievedChunk,
    fetch_section_chunks,
    hybrid_retrieve,
    needs_disambiguation,
    search_query,
    section_paths,
    try_direct_lookup,
    try_glossary_lookup,
    try_label_lookup,
    try_message_lookup,
)
from app.core.retrieval.query_preprocessing import extract_error_code, strip_error_codes, synonym_terms
from app.core.retrieval.reranking import rerank
from app.core.retrieval.title_match import matching_terms


def _merge_direct_lookup(results: list[RetrievedChunk], direct: RetrievedChunk | None) -> list[RetrievedChunk]:
    """Aggiunge il chunk del lookup esatto ai risultati (non li sostituisce), con il punteggio più alto se non c'era già."""
    if direct is None:
        return results
    if any(r.chunk_id == direct.chunk_id for r in results):
        return results
    top_score = max((r.score for r in results), default=1.0)
    direct.score = top_score * 1.5
    return sorted([direct, *results], key=lambda r: r.score, reverse=True)


_CROSS_REF_RE = re.compile(
    r"\b(?:cap(?:itolo)?|par(?:agrafo)?|sez(?:ione)?)\.?\s*(\d{1,2}(?:\.\d{1,2})+|\d{1,2})\b",
    re.IGNORECASE,
)
_MAX_CROSS_REF_CHUNKS = 3
_ERROR_CODE_LINE_RE = re.compile(r"\bE\d{2}\b")


def _cross_ref_scope(text: str, error_code: str | None) -> str:
    """Il tratto di `text` in cui cercare i rimandi: con un codice errore, solo dalla sua voce alla successiva (una tabella
    errori in un solo chunk ha i rimandi di tutti i codici).
    """
    if not error_code:
        return text
    match = re.search(rf"\b{re.escape(error_code)}\b", text)
    if match is None:
        return text
    following = _ERROR_CODE_LINE_RE.search(text, match.end())
    return text[match.start() : following.start() if following else len(text)]


def _expand_cross_references(
    reranked: list[tuple[RetrievedChunk, float]], settings: Settings, error_code: str | None = None
) -> list[tuple[RetrievedChunk, float]]:
    """Aggiunge i chunk delle sezioni a cui rimandano quelli scelti ("vedi cap. 2.1"), nello stesso documento e al massimo
    `_MAX_CROSS_REF_CHUNKS`; il punteggio è quello del chunk che contiene il rimando.
    """
    present = {chunk.chunk_id for chunk, _ in reranked}
    extra: list[tuple[RetrievedChunk, float]] = []
    for chunk, score in reranked:
        doc_id = chunk.metadata.get("doc_id")
        if not doc_id:
            continue
        for section_number in dict.fromkeys(_CROSS_REF_RE.findall(_cross_ref_scope(chunk.text, error_code))):
            for referenced in fetch_section_chunks(doc_id, section_number, settings):
                if len(extra) >= _MAX_CROSS_REF_CHUNKS:
                    return reranked + extra
                if referenced.chunk_id not in present:
                    present.add(referenced.chunk_id)
                    extra.append((referenced, score))
    return reranked + extra


def _disambiguation_answer(results: list[RetrievedChunk]) -> RagAnswer:
    """Fallback quando la domanda può riguardare più manuali; deciso prima del rerank, mostra il punteggio ibrido."""
    doc_ids = sorted({r.metadata.get("doc_id", "?") for r in results[:5]})
    question = "La domanda potrebbe riguardare più manuali: " + ", ".join(doc_ids) + ". Puoi specificare il modello?"
    return RagAnswer(
        answer_text=question,
        fallback=FallbackSuggestion(related_faqs=[], clarification_question=question, reason="disambiguation"),
        retrieved_chunks=[RetrievedChunkScore(chunk_id=r.chunk_id, score=r.score) for r in results[:5]],
        confidence=0.0,
    )


def _unknown_code(retrieval: "RankedRetrieval") -> bool:
    """La domanda nomina un codice errore che il manuale non contiene."""
    return bool(retrieval.error_code and retrieval.direct_chunk_id is None and retrieval.ranked)


def _query_notes(retrieval: "RankedRetrieval", settings: Settings) -> list[str]:
    """Note per l'utente su ciò che il sistema ha accertato della domanda (codice errore sconosciuto, filtro modello)."""
    notes = []
    if _unknown_code(retrieval):
        document = resolve_document_name(retrieval.ranked[0][0].metadata.get("doc_id", "?"), settings)
        notes.append(f"Il codice {retrieval.error_code} non compare nel manuale {document}: potrebbe essere di un altro modello.")
    if retrieval.scope_note:
        notes.append(retrieval.scope_note)
    return notes


def _model_note(retrieval: "RankedRetrieval") -> str:
    """La stessa nota per il modello generativo, perché non attribuisca un significato al codice."""
    return (
        f"il codice {retrieval.error_code} non compare nel manuale. Non attribuirgli un significato: scrivi che "
        "non è presente nel manuale e rispondi sul resto della domanda."
    )


def _glossary_note(chunk: RetrievedChunk) -> str:
    """Nota per il modello: la domanda nomina un termine che il manuale definisce solo nel glossario."""
    term = chunk.text.split(":", 1)[0].strip()
    return (
        f"la domanda riguarda «{term}», di cui il manuale parla nella definizione del glossario tra i frammenti. "
        "Rispondi con quella definizione; se dice chi esegue l'operazione (per esempio solo il tecnico di assistenza), "
        "la risposta è questa. Non usare procedure di altre operazioni con un nome simile."
    )


def _clarification_answer(clarification: Clarification, ranked: list[tuple[RetrievedChunk, float]]) -> RagAnswer:
    """Domanda di chiarimento tra operazioni simili: le opzioni sono domande pronte da rinviare."""
    return RagAnswer(
        answer_text=clarification.question,
        fallback=FallbackSuggestion(
            related_faqs=clarification.options,
            clarification_question=clarification.question,
            reason="disambiguation",
        ),
        retrieved_chunks=[RetrievedChunkScore(chunk_id=chunk.chunk_id, score=score) for chunk, score in ranked],
        confidence=0.0,
    )


def _low_confidence_answer(scored_chunks: list[tuple[RetrievedChunk, float]], reason: FallbackReason) -> RagAnswer:
    """Fallback deciso dopo il reranking, con i punteggi del cross-encoder dei migliori candidati."""
    related_faqs = []
    for chunk, _ in scored_chunks[:3]:
        section = chunk.metadata.get("section_path")
        if section and section not in related_faqs:
            related_faqs.append(section)
    clarification_question = "Non ho trovato una risposta sufficientemente precisa: puoi riformulare la domanda?"
    return RagAnswer(
        answer_text=clarification_question,
        fallback=FallbackSuggestion(
            related_faqs=related_faqs, clarification_question=clarification_question, reason=reason
        ),
        # Solo i migliori candidati, quanti nel caso di successo
        retrieved_chunks=[RetrievedChunkScore(chunk_id=chunk.chunk_id, score=score) for chunk, score in scored_chunks[:5]],
        confidence=0.0,
    )


_document_names: dict[tuple[str, str], str] = {}


def resolve_document_name(doc_id: str, settings: Settings | None = None) -> str:
    """Nome del file PDF del documento registrato all'ingestione, oppure `doc_id`; i nomi trovati restano in memoria."""
    settings = settings or get_settings()
    key = (doc_id, settings.sqlite_db_path)
    if key not in _document_names:
        document = get_document_file(doc_id, settings)
        if document is None:
            return doc_id
        _document_names[key] = document.file_name
    return _document_names[key]


def page_link(doc_id: str, pdf_page: int) -> str:
    """Link che apre il PDF del documento alla pagina `pdf_page` (numerazione del PDF, da 1)."""
    return f"/api/documents/{doc_id}#page={pdf_page}"


def printed_page(metadata: dict) -> int:
    """Pagina stampata su cui inizia il chunk (per gli indici senza etichette: indice PDF + 1)."""
    return metadata.get("page_label_start") or metadata.get("page_start", 0) + 1


def image_reference(img: dict, doc_id: str, document: str) -> ImageReference:
    """`ImageReference` da una voce `images` dei metadati del chunk (`img["page"]` è l'indice PDF da 0)."""
    return ImageReference(
        image_id=img["image_id"],
        document=document,
        page=img.get("page_label") or img["page"] + 1,
        bbox=tuple(img["bbox"]),
        description=img.get("description"),
        page_link=page_link(doc_id, img["page"] + 1),
    )


def _build_image_pool(chunks: list[RetrievedChunk], settings: Settings) -> dict[str, ImageReference]:
    """Indicizza per `image_id` tutte le immagini disponibili nei chunk di contesto."""
    pool: dict[str, ImageReference] = {}
    for chunk in chunks:
        doc_id = chunk.metadata.get("doc_id", "?")
        document = resolve_document_name(doc_id, settings)
        for img in chunk.metadata.get("images") or []:
            pool[img["image_id"]] = image_reference(img, doc_id, document)
    return pool


def printed_page_end(metadata: dict) -> int:
    """Numero di pagina stampato su cui finisce il chunk (stesso ripiego di `printed_page`)."""
    return metadata.get("page_label_end") or metadata.get("page_end", 0) + 1


def _citation(chunk: RetrievedChunk, settings: Settings) -> Citation:
    doc_id = chunk.metadata.get("doc_id", "?")
    page, page_end = printed_page(chunk.metadata), printed_page_end(chunk.metadata)
    return Citation(
        document=resolve_document_name(doc_id, settings),
        page=page,
        page_end=page_end if page_end > page else None,
        section_title=chunk.metadata.get("section_path", "?"),
        page_link=page_link(doc_id, chunk.metadata.get("page_start", 0) + 1),
    )


def context_citations(reranked: list[tuple[RetrievedChunk, float]], settings: Settings | None = None) -> list[Citation]:
    """Citazioni dei frammenti del contesto, senza ripetizioni: le fonti mostrate prima del testo nello streaming."""
    settings = settings or get_settings()
    unique = {(c.document, c.page, c.page_end, c.section_title): c for c in (_citation(chunk, settings) for chunk, _ in reranked)}
    return list(unique.values())


def _compliance_notices(cited: list[RetrievedChunk], settings: Settings) -> list[ComplianceNotice]:
    """Avvertenze delle sezioni citate, senza ripetizioni: prima la nota fiscale, poi le frasi del manuale."""
    notices: dict[str, ComplianceNotice] = {}
    for chunk in cited:
        doc_id = chunk.metadata.get("doc_id", "?")
        for note in chunk.metadata.get("compliance_notes") or []:
            citation = None
            if note.get("source_section"):
                citation = Citation(
                    document=resolve_document_name(doc_id, settings),
                    page=note["source_page"],
                    section_title=note["source_section"],
                    page_link=page_link(doc_id, note["source_pdf_page"]),
                )
            notices.setdefault(note["text"], ComplianceNotice(kind=note["kind"], text=note["text"], citation=citation))
    return sorted(notices.values(), key=lambda n: n.kind != "fiscale")


def _model_warnings(
    draft: RagAnswerDraft,
    by_source: dict[str, RetrievedChunk],
    fixed: list[ComplianceNotice],
    answer_texts: list[str],
    settings: Settings,
) -> list[ComplianceNotice]:
    """Le avvertenze scritte dal modello, citate dal primo frammento indicato.

    Si saltano quelle già dette: nelle avvertenze fisse, in un'altra del modello o nel testo della risposta (`answer_texts`,
    un blocco alla volta). Due testi sono lo stesso se l'80% delle parole del più corto compare nell'altro."""
    seen = [set(plain_text(n.text).split()) for n in fixed]
    said = [set(plain_text(text).split()) for text in answer_texts]
    notices = []
    for warning in draft.warnings:
        text = " ".join(warning.text.split())
        words = set(plain_text(text).split())
        if not words or any(len(words & other) >= 0.8 * min(len(words), len(other)) for other in seen if other):
            continue
        if any(len(words & block) >= 0.8 * len(words) for block in said):
            continue
        seen.append(words)
        notices.append(ComplianceNotice(kind="modello", text=text, citation=_citation(by_source[warning.sources[0]], settings)))
    return notices


def compliance_summary(notices: list[ComplianceNotice]) -> str | None:
    """Le avvertenze in una frase, per il campo `compliance_warning` della specifica."""
    if not notices:
        return None
    return " · ".join(("Operazione fiscale: " if n.kind == "fiscale" else "") + n.text for n in notices)


def confidence_level(score: float, exact_code_match: bool, settings: Settings) -> tuple[ConfidenceLevel, str]:
    """Livello di affidabilità e spiegazione, dal punteggio del miglior frammento citato (soglie in `Settings`)."""
    if exact_code_match:
        return "alta", "la risposta cita la voce del codice errore trovata per corrispondenza esatta"
    shown = f"{score:.2f}".replace(".", ",")
    if score >= settings.confidence_high_threshold:
        return "alta", f"punteggio di pertinenza del miglior frammento citato {shown}"
    if score >= settings.confidence_medium_threshold:
        return "media", f"punteggio di pertinenza del miglior frammento citato {shown}: verifica sul manuale"
    return "bassa", (
        f"punteggio di pertinenza del miglior frammento citato {shown}: il frammento potrebbe non rispondere "
        "alla domanda, verifica sul manuale prima di procedere"
    )


def _step_images(
    text: str, cited: list[RetrievedChunk], image_pool: dict[str, ImageReference]
) -> list[ImageReference]:
    """Immagini nominate dal testo di un passo ("vedi fig.2"), tra quelle dei frammenti che cita; "figura" senza numero vale
    solo se i frammenti citati hanno una sola immagine.
    """
    cited_ids = [img["image_id"] for chunk in cited for img in (chunk.metadata.get("images") or [])]
    ids: list[str] = []
    for fig_number in sorted(extract_fig_refs(text)):
        resolved = next((i for chunk in cited if (i := resolve_fig_image_id(fig_number, chunk))), None)
        if resolved:
            ids.append(resolved)
    if not ids and _GENERIC_FIG_MENTION_RE.search(text) and len(set(cited_ids)) == 1:
        ids.append(cited_ids[0])
    return [image_pool[i] for i in dict.fromkeys(ids) if i in image_pool]


def _receipt_images(
    cited: list[RetrievedChunk], image_pool: dict[str, ImageReference]
) -> list[ImageReference]:
    """Gli scontrini d'esempio (immagini) dei frammenti citati: un passo che li richiama li allega."""
    ids = [
        img["image_id"]
        for chunk in cited
        for img in (chunk.metadata.get("images") or [])
        if img.get("kind") == "scontrino"
    ]
    return [image_pool[i] for i in dict.fromkeys(ids) if i in image_pool]


def compose_answer_text(steps: list[Step]) -> str:
    """Testo unico della risposta: introduzione, passi numerati, chiusura."""
    parts = []
    for step in steps:
        parts.append(f"{step.order}. {step.instruction}" if step.kind == "step" else step.instruction)
    return "\n".join(parts)


def _resolve_answer(
    draft: RagAnswerDraft,
    reranked: list[tuple[RetrievedChunk, float]],
    settings: Settings,
    direct_chunk_id: str | None = None,
) -> RagAnswer:
    """La `RagAnswer` finale dal draft: citazioni e immagini per passo, avvertenze, affidabilità.

    Documento, pagina e link vengono dal frammento citato, mai dal testo del modello; la `confidence` è il punteggio del
    miglior frammento citato.
    """
    chunks = [chunk for chunk, _ in reranked]
    score_by_id = {chunk.chunk_id: score for chunk, score in reranked}
    by_source = dict(zip(source_ids(len(chunks)), chunks))
    image_pool = _build_image_pool(chunks, settings)
    steps = []
    for kind, order, block in draft.blocks():
        cited = [by_source[s] for s in dict.fromkeys(block.sources)]
        note = semantic_similarity_note(block.text, cited, settings)
        step_images = _step_images(block.text, cited, image_pool)
        if RECEIPT_REFERENCE in block.text:  # il passo rimanda allo scontrino: l'immagine deve esserci davvero
            step_images = list({img.image_id: img for img in [*step_images, *_receipt_images(cited, image_pool)]}.values())
        steps.append(
            Step(
                kind=kind,
                order=order,
                instruction=block.text,
                citations=[_citation(chunk, settings) for chunk in cited],
                images=step_images,
                grounding_notes=[note] if note else [],
            )
        )

    citations = list({(c.document, c.page, c.page_end, c.section_title): c for s in steps for c in s.citations}.values())
    cited_chunks = {by_source[src].chunk_id: by_source[src] for _, _, block in draft.blocks() for src in block.sources}
    # Immagini dei passi, poi quelle scelte dal modello tra le immagini dei frammenti citati.
    cited_image_ids = {img["image_id"] for chunk in cited_chunks.values() for img in (chunk.metadata.get("images") or [])}
    chosen = [image_pool[i] for i in draft.image_ids if i in cited_image_ids and i in image_pool]
    images = list({img.image_id: img for img in [*(i for s in steps for i in s.images), *chosen]}.values())
    notices = _compliance_notices(list(cited_chunks.values()), settings)
    notices += _model_warnings(draft, by_source, notices, [s.instruction for s in steps], settings)
    confidence = max(score_by_id[cid] for cid in cited_chunks)
    level, reason = confidence_level(confidence, direct_chunk_id in cited_chunks, settings)
    return RagAnswer(
        answer_text=compose_answer_text(steps),
        form=draft.form,
        steps=steps,
        citations=citations,
        images=images,
        compliance_warning=compliance_summary(notices),
        compliance_notes=notices,
        fallback=None,
        retrieved_chunks=[RetrievedChunkScore(chunk_id=chunk.chunk_id, score=score) for chunk, score in reranked],
        confidence=confidence,
        confidence_level=level,
        confidence_reason=reason,
    )


def _record_fallback(reason: str) -> None:
    FALLBACK_TOTAL.labels(reason=reason).inc()


ContextCallback = Callable[[list[tuple[RetrievedChunk, float]]], None]


def answer_query(
    query: str,
    settings: Settings | None = None,
    model_filter: str | None = None,
    on_context: ContextCallback | None = None,
) -> RagAnswer:
    """Risponde a una domanda e ne registra i tempi in `RagAnswer.timing`.

    `model_filter`: manuale indicato dall'utente. `on_context`: chiamata con i frammenti scelti subito prima della
    generazione (streaming a due fasi); non si chiama se il retrieval decide un fallback.
    """
    settings = settings or get_settings()
    QUERIES_TOTAL.inc()
    e2e_start = time.perf_counter()
    answer, timing = _answer_query(query, settings, model_filter, on_context)
    timing.e2e_seconds = time.perf_counter() - e2e_start
    E2E_LATENCY.observe(timing.e2e_seconds)
    answer.timing = timing
    return answer


RetrievalDecision = Literal["answer", "no_results", "disambiguation", "low_confidence"]


@dataclass
class RankedRetrieval:
    """Esito delle fasi prima della generazione.

    `ranked` contiene tutti i candidati riordinati (la valutazione calcola hit@k per ogni k) ed è vuoto se la decisione
    arriva prima del rerank. `search_text` è il testo usato da BM25.
    """

    query: str
    search_text: str
    candidates: list[RetrievedChunk]
    ranked: list[tuple[RetrievedChunk, float]]
    error_code: str | None
    direct_chunk_id: str | None
    decision: RetrievalDecision
    timing: QueryTiming
    clarification: Clarification | None = None
    scope_note: str | None = None
    label_chunk_id: str | None = None  # voce trovata per etichetta di figura o per glossario


def retrieve_and_rank(
    query: str, settings: Settings | None = None, model_filter: str | None = None
) -> RankedRetrieval:
    """Retrieval, lookup, filtro per manuale, reranking e decisione se rispondere; usata anche da `scripts/evaluate.py`."""
    settings = settings or get_settings()

    retrieval_start = time.perf_counter()
    with span("retrieval"):
        results = hybrid_retrieve(query, settings=settings)
    retrieval_seconds = time.perf_counter() - retrieval_start
    RETRIEVAL_LATENCY.observe(retrieval_seconds)
    CHUNKS_RETRIEVED.observe(len(results))
    timing = QueryTiming(retrieval_seconds=retrieval_seconds)

    code = extract_error_code(query)
    direct = None
    if code:
        direct = try_direct_lookup(code, settings)
    else:
        # Nessun codice: un messaggio del display in maiuscolo ("TESTINA SOLLEVATA") si cerca tra le voci degli errori.
        direct = try_message_lookup(query, settings)
    results = _merge_direct_lookup(results, direct)

    scope_note = None
    scoped_docs: set[str] = set()
    if model_filter and model_filter.strip():
        scoped_docs = resolve_model_filter(model_filter, settings)
        if not scoped_docs:
            scope_note = (
                f"Nessun manuale indicizzato corrisponde al modello «{model_filter.strip()}»: "
                "ho cercato in tutti i manuali."
            )
    results = scope_results(results, scoped_docs, settings)
    if direct is not None and not any(r.chunk_id == direct.chunk_id for r in results):
        direct = None  # il codice è di un altro manuale rispetto a quello scelto
    direct_chunk_id = direct.chunk_id if direct is not None else None

    # Casella di figura o termine del solo glossario nominati dalla domanda: il chunk entra nel contesto anche con un
    # punteggio basso, ma non diventa primo. Il glossario prima: confronta parola per parola, le etichette per prefisso.
    label = (try_glossary_lookup(query, settings) or try_label_lookup(query, settings)) if direct is None else None
    if label is not None:
        label = next(iter(scope_results([label], scoped_docs, settings)), None)
    if label is not None and not any(r.chunk_id == label.chunk_id for r in results):
        results = [*results, label]
    label_chunk_id = label.chunk_id if label is not None else None

    def outcome(
        decision: RetrievalDecision,
        ranked: list[tuple[RetrievedChunk, float]],
        clarification: Clarification | None = None,
    ) -> RankedRetrieval:
        return RankedRetrieval(
            query,
            search_query(query, settings),
            results,
            ranked,
            code,
            direct_chunk_id,
            decision,
            timing,
            clarification,
            scope_note,
            label_chunk_id,
        )

    if not results:
        return outcome("no_results", [])
    if needs_disambiguation(results, settings=settings):
        return outcome("disambiguation", [])

    # Un codice che il manuale non ha è una parola che nessun frammento contiene: il rerank valuta la domanda senza.
    rerank_query = strip_error_codes(query) if code and direct is None else query
    rerank_start = time.perf_counter()
    with span("rerank", n_candidates=len(results)):
        ranked = rerank(rerank_query, results, top_k=len(results), settings=settings)
    timing.rerank_seconds = time.perf_counter() - rerank_start
    RERANK_LATENCY.observe(timing.rerank_seconds)

    # Operazioni diverse con lo stesso nome (storno, annullo, reso): meglio chiedere che rispondere sulla sbagliata.
    clarification = find_clarification(query, ranked, settings)
    if clarification is not None:
        return outcome("disambiguation", ranked, clarification)

    # Un lookup esatto conta più del punteggio del cross-encoder, che sulle domande brevi resta sotto soglia.
    rerank_hit = bool(ranked) and ranked[0][1] >= settings.rerank_confidence_threshold
    sure = rerank_hit or direct_chunk_id or label_chunk_id
    if not sure and _title_supports_top(query, ranked, settings):
        return outcome("answer", ranked)
    return outcome("answer" if sure else "low_confidence", ranked)


def _title_supports_top(query: str, ranked: list[tuple[RetrievedChunk, float]], settings: Settings) -> bool:
    """Punteggio basso ma una parola rara della domanda (o dei suoi sinonimi) è nel titolo della prima sezione."""
    if not ranked or ranked[0][1] < settings.title_match_min_score:
        return False
    top = ranked[0][0]
    words = f"{strip_error_codes(query)} {' '.join(synonym_terms(query))}"
    return bool(
        matching_terms(words, top.metadata.get("section_path", ""), section_paths(settings), settings.title_match_max_titles)
    )


def _answer_query(
    query: str,
    settings: Settings,
    model_filter: str | None = None,
    on_context: ContextCallback | None = None,
) -> tuple[RagAnswer, QueryTiming]:
    retrieval = retrieve_and_rank(query, settings, model_filter)
    query, timing = retrieval.query, retrieval.timing

    if retrieval.decision == "no_results":
        _record_fallback("no_results")
        HIT_AT_K_TOTAL.labels(hit="false").inc()
        return _low_confidence_answer([], "no_results"), timing

    if retrieval.decision == "disambiguation":
        _record_fallback("disambiguation")
        HIT_AT_K_TOTAL.labels(hit="false").inc()
        if retrieval.clarification is not None:
            return _clarification_answer(retrieval.clarification, retrieval.ranked[: settings.rerank_top_k]), timing
        return _disambiguation_answer(retrieval.candidates), timing

    hit = retrieval.decision == "answer"
    HIT_AT_K_TOTAL.labels(hit="true" if hit else "false").inc()
    if not hit:
        _record_fallback("low_confidence")
        answer = _low_confidence_answer(retrieval.ranked[: settings.rerank_top_k], "low_confidence")
        answer.query_notes = _query_notes(retrieval, settings)
        return answer, timing

    reranked = select_generation_context(retrieval, settings)
    top_chunks = [chunk for chunk, _ in reranked]
    notes = _query_notes(retrieval, settings)
    if on_context is not None:
        on_context(reranked)

    generation_start = time.perf_counter()
    try:
        # Frammenti molto pertinenti: un "assente" del modello si contesta (glossario sì, etichette di figura no).
        glossary_chunk = next(
            (
                chunk
                for chunk, _ in retrieval.ranked
                if chunk.chunk_id == retrieval.label_chunk_id and chunk.metadata.get("chunk_type") == "glossary"
            ),
            None,
        )
        glossary_hit = glossary_chunk is not None
        strong_retrieval = (
            retrieval.direct_chunk_id is not None
            or glossary_hit
            or retrieval.ranked[0][1] >= settings.fallback_rescue_threshold
        )
        with span("generation", n_chunks=len(top_chunks)) as generation_span:
            draft, ttft_seconds = generate_answer(
                query,
                top_chunks,
                settings=settings,
                notes=[
                    *([_model_note(retrieval)] if _unknown_code(retrieval) else []),
                    *([_glossary_note(glossary_chunk)] if glossary_chunk is not None else []),
                ]
                or None,
                rescue_fallback=strong_retrieval,
            )
            generation_span["ttft_seconds"] = None if ttft_seconds is None else round(ttft_seconds, 3)
    except ValueError as exc:
        timing.generation_seconds = time.perf_counter() - generation_start
        GENERATION_LATENCY.observe(timing.generation_seconds)
        # Anche dopo i nuovi tentativi la risposta citava elementi assenti dai frammenti: mai mostrarla.
        reason: FallbackReason = "ungrounded" if isinstance(exc, UngroundedAnswerError) else "generation_failed"
        _record_fallback(reason)
        return _low_confidence_answer(reranked, reason), timing
    timing.generation_seconds = time.perf_counter() - generation_start
    timing.generation_ttft_seconds = ttft_seconds
    GENERATION_LATENCY.observe(timing.generation_seconds)

    if is_true_absent_fallback(draft):
        _record_fallback("model_fallback")
        return _low_confidence_answer(reranked, "model_fallback"), timing

    answer = _resolve_answer(draft, reranked, settings, retrieval.direct_chunk_id)
    answer.query_notes = notes
    IMAGES_ATTACHED.observe(len(answer.images))
    return answer, timing


def select_generation_context(retrieval: RankedRetrieval, settings: Settings) -> list[tuple[RetrievedChunk, float]]:
    """Frammenti (con punteggio) passati al modello e al pannello "Perché".

    I primi `rerank_top_k`, tenuti se superano il pavimento assoluto e la frazione del punteggio migliore; sono esenti il
    chunk del lookup esatto e quello di figura o glossario. Se il filtro toglie tutto resta il migliore. Poi i rimandi.
    """
    reranked = retrieval.ranked[: settings.rerank_top_k]
    direct_chunk_id = retrieval.direct_chunk_id

    top_score = reranked[0][1] if reranked else 0.0
    cutoff = max(settings.chunk_confidence_floor, top_score * settings.chunk_confidence_margin)
    exempt = {direct_chunk_id, retrieval.label_chunk_id} - {None}
    filtered = [(chunk, score) for chunk, score in reranked if score >= cutoff or chunk.chunk_id in exempt]
    if retrieval.label_chunk_id and not any(chunk.chunk_id == retrieval.label_chunk_id for chunk, _ in filtered):
        # Il chunk di figura o glossario può stare oltre i primi `rerank_top_k`: si aggiunge.
        filtered += [(c, s) for c, s in retrieval.ranked if c.chunk_id == retrieval.label_chunk_id]
    reranked = filtered or reranked[:1]
    return _expand_cross_references(reranked, settings, error_code=retrieval.error_code)
