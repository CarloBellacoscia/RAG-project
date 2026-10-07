"""Chiamata al modello generativo via Ollama: schema JSON vincolato, validazione deterministica, nuovi tentativi.

Lo streaming serve solo a misurare il tempo al primo token: la risposta torna al chiamante completa e validata.
"""
import difflib
import re
import time

import ollama
import structlog
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.core.generation.entities import (
    Entity,
    bracketed_key_names,
    plain_text,
    unsupported_entities,
)
from app.core.generation.prohibitions import violated_prohibitions
from app.core.generation.prompt import build_prompt, source_ids
from app.core.generation.schema import RagAnswerDraft
from app.core.observability.metrics import (
    GENERATION_REJECTED_TOTAL,
    GENERATION_TTFT_LATENCY,
)
from app.core.retrieval.hybrid_retrieval import RetrievedChunk

# Il modello a volte apre il testo con l'etichetta della forma ("PROCEDURA:")
_FORM_LABEL_PREFIX_RE = re.compile(r"^\s*(?:procedura|spiegazione)\b\s*:?\s*", re.IGNORECASE)
# Id di frammento finiti nel testo nonostante il divieto del prompt ("(S2)", "frammento S1").
_LEAKED_SOURCE_ID_RE = re.compile(r"\s*[(\[]?\s*(?:(?:il |nel )?frammento |fonte )?\bS\d{1,2}\b[)\]]?", re.IGNORECASE)
_LEADING_ENUM_RE = re.compile(r"^\s*\d{1,2}[.)]\s+")
# Il modello a volte scrive nel testo la parola dello schema ("(sources: S2)") o l'etichetta della riga dei divieti
_LEAKED_SOURCES_LABEL_RE = re.compile(r"\s*[(\[]?\s*\bsources?\b\s*:?", re.IGNORECASE)
_LEADING_PROHIBITION_LABEL_RE = re.compile(r"^\s*divieti\s*:\s*", re.IGNORECASE)
# Lo scontrino d'esempio è un'immagine allegata: ricopiato nel passo diventa un elenco illeggibile di voci
RECEIPT_REFERENCE = "(vedi lo scontrino d'esempio allegato)"
_RECEIPT_MARKER_RE = re.compile(r"\[Scontrino d'esempio[^\]\n]*\]")
_RECEIPT_MIN_SEPARATORS = 3

logger = structlog.get_logger(__name__)


class UngroundedAnswerError(ValueError):
    """Dopo tutti i tentativi, la risposta cita elementi assenti dai frammenti o ne contraddice un divieto."""


def is_true_absent_fallback(draft: RagAnswerDraft) -> bool:
    """Il modello dichiara che i frammenti non rispondono: `fallback` valorizzato e nessun passo.

    Un `fallback` accanto a dei passi è eccesso di cautela e la risposta resta valida.
    """
    return draft.fallback is not None and not draft.steps


def strip_form_label(text: str) -> str:
    """Toglie l'etichetta della forma ("PROCEDURA:", "Spiegazione") quando apre un testo."""
    return _FORM_LABEL_PREFIX_RE.sub("", text, count=1)


def strip_receipt_copy(text: str) -> str:
    """Sostituisce con un rimando la copia dello scontrino d'esempio (marcatore o voci separate da " | "), lasciando il resto
    della frase.
    """
    text = _RECEIPT_MARKER_RE.sub(RECEIPT_REFERENCE, text)
    if text.count(" | ") < _RECEIPT_MIN_SEPARATORS:
        return text
    first, last = text.find(" | "), text.rfind(" | ")
    start = max(text.rfind(": ", 0, first), text.rfind(". ", 0, first))
    start = start + 2 if start >= 0 else 0
    end = text.find(". ", last)
    end = end if end >= 0 else len(text)
    return (text[:start] + RECEIPT_REFERENCE + text[end:]).strip()


def clean_text(text: str) -> str:
    """Etichetta della forma, id di frammento, numerazione iniziale e copia dello scontrino tolti dal testo di un blocco."""
    text = strip_receipt_copy(text)
    text = strip_form_label(text)
    text = _LEAKED_SOURCES_LABEL_RE.sub("", text)
    text = _LEAKED_SOURCE_ID_RE.sub("", text)
    text = _LEADING_PROHIBITION_LABEL_RE.sub("", text)
    return _LEADING_ENUM_RE.sub("", text).strip()


def draft_json_schema(allowed_sources: list[str]) -> dict:
    """Schema JSON di `RagAnswerDraft` con `sources` limitato agli id del contesto (enum)."""
    schema = RagAnswerDraft.model_json_schema()
    schema["$defs"]["SourcedText"]["properties"]["sources"]["items"]["enum"] = allowed_sources
    return schema


def find_problems(
    draft: RagAnswerDraft, sources_by_id: dict[str, RetrievedChunk], query: str
) -> tuple[list[str], str | None]:
    """Problemi che rendono il draft inaccettabile e il loro tipo prevalente ("grounding", "divieto" o "forma").

    Per ogni blocco: fonti esistenti, ogni tasto, codice, numero o messaggio presente nei frammenti citati o nella
    domanda, nessun divieto dei frammenti contraddetto.
    """
    if is_true_absent_fallback(draft):
        return [], None
    if not draft.steps:
        return ["la risposta non contiene passi né un fallback"], "forma"

    key_names = bracketed_key_names([chunk.text for chunk in sources_by_id.values()])
    problems: list[str] = []
    kinds: set[str] = set()
    for kind, order, block in draft.checked_blocks():
        label = {"intro": "introduzione", "closing": "chiusura", "warning": f"avvertenza {order}"}.get(kind, f"passo {order}")
        if not block.text.strip():
            kinds.add("forma")
            problems.append(f"{label}: testo vuoto")
            continue
        unknown = [s for s in block.sources if s not in sources_by_id]
        if unknown:
            kinds.add("forma")
            problems.append(f"{label}: id di frammento inesistenti {unknown}")
            continue
        cited_texts = [sources_by_id[s].text for s in block.sources]
        missing = unsupported_entities(block.text, [*cited_texts, query], key_names)
        if missing:
            kinds.add("grounding")
            problems.append(
                f"{label}: assenti dai frammenti citati ({', '.join(block.sources)}): "
                + ", ".join(_with_location(e, block.text, sources_by_id, query, key_names) for e in missing)
            )
        for prohibition in violated_prohibitions(block.text, cited_texts):
            kinds.add("divieto")
            problems.append(
                f'{label}: indica di fare ciò che il manuale vieta. I frammenti citati dicono: "{prohibition.sentence}" '
                "Non spiegare come farlo: riporta il divieto con le parole del frammento"
            )
    if not problems:
        return [], None
    return problems, next(k for k in ("grounding", "divieto", "forma") if k in kinds)


def _with_location(
    entity: Entity, text: str, sources_by_id: dict[str, RetrievedChunk], query: str, key_names: frozenset[str]
) -> str:
    """L'elemento mancante e i frammenti che lo contengono, o il messaggio più simile del manuale.

    Senza l'indicazione il modello ripete lo stesso errore a ogni tentativo; la citazione la corregge lui.
    """
    found = [sid for sid, chunk in sources_by_id.items() if entity not in unsupported_entities(text, [chunk.text, query], key_names)]
    if found:
        return f"{entity} (si trova in {', '.join(found)})"
    if entity.kind == "messaggio":
        close = closest_message(entity.value, [chunk.text for chunk in sources_by_id.values()])
        if close:
            return f'{entity} (non si trova in nessun frammento; il più simile nel manuale è "{close}")'
    return f"{entity} (non si trova in nessun frammento)"


_MESSAGE_CUTOFF = 0.8
_EDGE_PUNCTUATION = " 	\"'«»“”.,;:"


def closest_message(value: str, texts: list[str]) -> str | None:
    """Il passaggio dei frammenti più simile a un messaggio scritto male ("connesa" per "CONNESSA"), confrontando finestre
    di tante parole quante ne ha il messaggio.
    """
    target = plain_text(value)
    size = max(len(value.split()), 1)
    best, best_ratio = None, _MESSAGE_CUTOFF
    for text in texts:
        for line in text.splitlines():
            words = line.split()
            for start in range(max(len(words) - size + 1, 1)):
                window = " ".join(words[start : start + size]).strip(_EDGE_PUNCTUATION)
                ratio = difflib.SequenceMatcher(None, target, plain_text(window)).ratio()
                if window and ratio > best_ratio:
                    best, best_ratio = window, ratio
    return best


def _feedback_message(problems: list[str]) -> str:
    return (
        "La risposta precedente non è accettabile:\n"
        + "\n".join(f"- {p}" for p in problems)
        + "\nRiscrivi la risposta completa. Ogni tasto, numero, codice o messaggio deve comparire "
        "nei frammenti indicati nelle \"sources\" di quel blocco: se un'informazione non è nei "
        "frammenti, non scriverla; se è in un altro frammento, indica quel frammento. "
        "Non indicare mai di fare ciò che i frammenti vietano."
    )


def _rescue_message() -> str:
    return (
        "Hai dichiarato che i frammenti non rispondono, ma il sistema li ha trovati molto pertinenti alla "
        "domanda. Rispondi con ciò che i frammenti dicono (anche una nota, una definizione o un dettaglio "
        "collegato conta): se manca solo un dettaglio, scrivi cosa il manuale non indica. Usa il fallback "
        "soltanto se nessun frammento tratta l'argomento della domanda."
    )


def generate_answer(
    query: str,
    context_chunks: list[RetrievedChunk],
    settings: Settings | None = None,
    max_retries: int | None = None,
    notes: list[str] | None = None,
    rescue_fallback: bool = False,
) -> tuple[RagAnswerDraft, float]:
    """Genera e valida una `RagAnswerDraft`; ritorna `(draft, ttft_seconds)` del primo tentativo.

    Ogni nuovo tentativo riceve la risposta precedente e i problemi trovati. `notes`: fatti accertati dal codice sulla
    domanda. `rescue_fallback`: un "assente" del modello riceve un tentativo in più, che non consuma quelli di
    correzione. Se tutti falliscono solleva `UngroundedAnswerError` (grounding o divieto) o `ValueError`.
    """
    settings = settings or get_settings()
    max_retries = max_retries if max_retries is not None else settings.generation_max_retries

    ids = source_ids(len(context_chunks))
    sources_by_id = dict(zip(ids, context_chunks))
    client = ollama.Client(host=settings.ollama_host, timeout=settings.ollama_timeout_seconds)
    schema = draft_json_schema(ids)
    messages = [
        {"role": "system", "content": build_prompt(query, context_chunks)},
        {"role": "user", "content": query + "".join(f"\n\nNota: {note}" for note in notes or [])},
    ]

    first_ttft: float | None = None
    problems: list[str] = []
    reason: str | None = None
    rescued = False
    for attempt in range(max_retries + 1 + (1 if rescue_fallback else 0)):
        request_start = time.perf_counter()
        stream = client.chat(
            model=settings.ollama_model,
            messages=messages,
            format=schema,
            options={"temperature": 0.1 if attempt == 0 else 0.0, "num_ctx": settings.ollama_num_ctx},
            think=settings.ollama_think,
            keep_alive=settings.ollama_keep_alive,
            stream=True,
        )
        content_parts: list[str] = []
        for chunk in stream:
            if not content_parts:
                ttft = time.perf_counter() - request_start
                if first_ttft is None:
                    first_ttft = ttft
                    GENERATION_TTFT_LATENCY.observe(ttft)
            content_parts.append(chunk["message"]["content"])
        content = "".join(content_parts)

        try:
            draft = RagAnswerDraft.model_validate_json(content)
        except ValidationError as exc:
            details = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5])
            problems, reason = [f"JSON non conforme allo schema ({details})"], "schema"
        else:
            for _, _, block in draft.checked_blocks():
                block.text = clean_text(block.text)
            if rescue_fallback and not rescued and is_true_absent_fallback(draft):
                rescued = True
                logger.info("generation_fallback_rescue", attempt=attempt + 1)
                GENERATION_REJECTED_TOTAL.labels(reason="rescue").inc()
                messages = [*messages[:2], {"role": "assistant", "content": content}, {"role": "user", "content": _rescue_message()}]
                continue
            problems, reason = find_problems(draft, sources_by_id, query)
            if not problems:
                return draft, first_ttft or 0.0

        GENERATION_REJECTED_TOTAL.labels(reason=reason).inc()
        logger.warning("generation_attempt_rejected", attempt=attempt + 1, reason=reason, problems=problems)

        messages = [*messages[:2], {"role": "assistant", "content": content}, {"role": "user", "content": _feedback_message(problems)}]

    error = UngroundedAnswerError if reason in ("grounding", "divieto") else ValueError
    raise error(f"Generazione non valida dopo {max_retries + 1} tentativi: {'; '.join(problems)}")
