"""Valutazione del sistema RAG su `eval/questions.yaml`.

Modalità `retrieval` (default, senza Ollama): il percorso di produzione fino alla decisione rispondi/fallback
(`rag_pipeline.retrieve_and_rank`). Modalità `full`: in più `answer_query` (generazione e controllo) con esito, citazioni,
testo e tempi. L'indice è separato da quello dell'app (`--index-dir`, default `eval/.index/`), costruito dal PDF se manca
o con `--rebuild-index`. Risultati in `eval/results/<data>_<modalità>[_<etichetta>].json` e `.md`; le metriche sono
in `eval/README.md`.

Uso:
    python scripts/evaluate.py --mode retrieval --rebuild-index --no-key-sequences --no-ocr
    python scripts/evaluate.py --mode full
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPECTED_OUTCOMES = ("risposta", "fallback", "disambiguazione")
FALLBACK_REASONS = ("no_results", "disambiguation", "low_confidence", "generation_failed", "ungrounded", "model_fallback")
HIT_KS = (1, 3, 5)
E2E_TARGET_SECONDS = 8.0
REJECTION_REASONS = ("schema", "forma", "grounding", "divieto")
CONFIDENCE_LEVELS = ("alta", "media", "bassa")
# Domanda di riscaldamento fuori dal set: con una del set Ollama riuserebbe la cache del prompt e falserebbe il primo token
WARMUP_QUESTION = "Come si stampa il riepilogo delle programmazioni?"
_INDEX_MARKER = ".eval-index"
_SECTION_NUMBER_RE = re.compile(r"\d{1,2}(?:\.\d{1,2})*")


# --- Set di domande -----------------------------------------------------------


@dataclass
class Question:
    """Una domanda annotata: cosa deve essere recuperato e quale esito è atteso."""

    id: str
    domanda: str
    categoria: str
    esito_atteso: str
    sezioni: list[str] = field(default_factory=list)
    codici: list[str] = field(default_factory=list)
    termini: list[str] = field(default_factory=list)
    nota: str | None = None
    # Riferimento per il giudice (scripts/judge.py): la risposta di un esperto (discorsiva) e le cose da non dire.
    risposta_attesa: dict[str, Any] | None = None

    @property
    def has_targets(self) -> bool:
        return bool(self.sezioni or self.codici or self.termini)


REFERENCE_FILE = "risposte_attesa.yaml"


def _merge_references(raws: list[dict[str, Any]], references: Path) -> None:
    """Unisce alle domande le `risposta_attesa` del file dedicato (`risposte:` id -> riferimento), in place."""
    if not references.exists():
        return
    refs = (yaml.safe_load(references.read_text(encoding="utf-8")) or {}).get("risposte") or {}
    by_id = {raw["id"]: raw for raw in raws}
    unknown = sorted(set(refs) - set(by_id))
    if unknown:
        raise ValueError(f"{references.name}: id non presenti nel set di domande: {unknown}")
    for qid, reference in refs.items():
        if by_id[qid].get("risposta_attesa") is not None:
            raise ValueError(f"{qid}: risposta_attesa sia in questions.yaml sia in {references.name}")
        by_id[qid]["risposta_attesa"] = reference


def load_questions(path: Path, references: Path | None = None) -> tuple[int, list[Question]]:
    """Legge e valida il set di domande; ritorna (versione del set, domande).

    Le risposte attese stanno in `risposte_attesa.yaml` accanto al set (o in `references`), se esiste.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    raws = data["domande"]
    _merge_references(raws, references if references is not None else path.with_name(REFERENCE_FILE))
    questions = [Question(**raw) for raw in raws]

    ids = [q.id for q in questions]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"id duplicati nel set di domande: {duplicates}")
    for q in questions:
        if q.esito_atteso not in EXPECTED_OUTCOMES:
            raise ValueError(f"{q.id}: esito_atteso '{q.esito_atteso}' non valido, ammessi {EXPECTED_OUTCOMES}")
        if q.esito_atteso == "fallback" and q.has_targets:
            raise ValueError(f"{q.id}: una domanda con fallback atteso non deve avere sezioni/codici/termini")
        if q.esito_atteso != "fallback" and not q.has_targets:
            raise ValueError(f"{q.id}: indicare almeno una sezione, un codice o un termine atteso")
        if q.risposta_attesa is not None:
            _validate_expected_answer(q)
    return int(data.get("versione", 0)), questions


EXPECTED_ANSWER_KEYS = ("risposta", "non_deve")


def _validate_expected_answer(q: Question) -> None:
    """`risposta_attesa`: solo per esito `risposta`; `risposta` testo non vuoto, `non_deve` facoltativo (lista di stringhe)."""
    if q.esito_atteso != "risposta":
        raise ValueError(f"{q.id}: risposta_attesa ammessa solo con esito_atteso 'risposta'")
    expected = q.risposta_attesa
    if not isinstance(expected, dict):
        raise ValueError(f"{q.id}: risposta_attesa deve essere un dizionario")
    unknown = sorted(set(expected) - set(EXPECTED_ANSWER_KEYS))
    if unknown:
        raise ValueError(f"{q.id}: chiavi di risposta_attesa sconosciute {unknown}, ammesse {EXPECTED_ANSWER_KEYS}")
    text = expected.get("risposta")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{q.id}: risposta_attesa.risposta deve essere un testo non vuoto")
    values = expected.get("non_deve", [])
    if not isinstance(values, list) or not all(isinstance(v, str) and v.strip() for v in values):
        raise ValueError(f"{q.id}: risposta_attesa.non_deve deve essere una lista di stringhe non vuote")


# --- Rilevanza e metriche (funzioni pure, testate in tests/test_evaluate.py) --


def section_number(section_path: str | None) -> str | None:
    """Numero di sezione in testa a `section_path` ("4.10.3 OPERAZIONE DI STORNO" -> "4.10.3")."""
    first = (section_path or "").split(maxsplit=1)
    if first and _SECTION_NUMBER_RE.fullmatch(first[0]):
        return first[0]
    return None


def is_relevant(question: Question, chunk: Any) -> bool:
    """Il chunk (`.text`, `.metadata`) soddisfa almeno uno degli obiettivi della domanda."""
    meta = chunk.metadata
    if meta.get("error_code") and meta["error_code"] in question.codici:
        return True
    number = section_number(meta.get("section_path"))
    if number is not None and number in question.sezioni:
        return True
    if meta.get("chunk_type") == "glossary" and question.termini:
        term = chunk.text.split(":", 1)[0].strip().lower()
        return term in {t.lower() for t in question.termini}
    return False


def first_relevant_rank(question: Question, chunks: list[Any]) -> int | None:
    """Posizione (da 1) del primo chunk rilevante, `None` se nessuno lo è."""
    return next((i for i, chunk in enumerate(chunks, start=1) if is_relevant(question, chunk)), None)


def retrieval_outcome_ok(expected: str, decision: str) -> bool:
    """La decisione presa prima della generazione è coerente con l'esito atteso."""
    if expected == "risposta":
        return decision == "answer"
    if expected == "disambiguazione":
        return decision == "disambiguation"
    return decision != "answer"


def answer_correct(result: dict[str, Any]) -> bool:
    """Esito finale atteso e, per una risposta con obiettivi, almeno una citazione pertinente."""
    if not result.get("esito_finale_ok"):
        return False
    return result["esito_finale"] != "risposta" or not result["ha_obiettivi"] or result["citazione_pertinente"]


def percentile(values: list[float], pct: float) -> float | None:
    """Percentile nearest-rank; `None` su lista vuota."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


def _ratio(num: int, den: int) -> dict[str, Any]:
    return {"n": num, "su": den, "quota": round(num / den, 3) if den else None}


def _latency_summary(values: list[float]) -> dict[str, float | None]:
    return {
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values) if values else None,
    }


def aggregate(results: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    """Metriche aggregate a partire dai risultati per domanda."""
    with_targets = [r for r in results if r["ha_obiettivi"]]
    ranks = [r["rank_rerank"] for r in with_targets]
    summary: dict[str, Any] = {
        "domande": len(results),
        "domande_con_obiettivi": len(with_targets),
        "recall@candidati": _ratio(sum(r["rank_ibrido"] is not None for r in with_targets), len(with_targets)),
        **{f"hit@{k}": _ratio(sum(rank is not None and rank <= k for rank in ranks), len(with_targets)) for k in HIT_KS},
        "mrr": round(sum(1 / rank for rank in ranks if rank) / len(with_targets), 3) if with_targets else None,
        "decisione_per_esito_atteso": {
            expected: _ratio(
                sum(r["decisione_ok"] for r in results if r["esito_atteso"] == expected),
                sum(r["esito_atteso"] == expected for r in results),
            )
            for expected in EXPECTED_OUTCOMES
        },
        "risposta_possibile": _ratio(
            sum(r["esito_atteso"] == "risposta" and r["ok_prima_della_generazione"] for r in results),
            sum(r["esito_atteso"] == "risposta" for r in results),
        ),
        "ok_prima_della_generazione": _ratio(sum(r["ok_prima_della_generazione"] for r in results), len(results)),
        "fallback_indebiti": sum(r["esito_atteso"] == "risposta" and r["decisione"] != "answer" for r in results),
        "procede_su_fuori_ambito": sum(r["esito_atteso"] == "fallback" and r["decisione"] == "answer" for r in results),
        "latenze_s": {
            "retrieval": _latency_summary([r["tempi"]["retrieval"] for r in results]),
            "rerank": _latency_summary([r["tempi"]["rerank"] for r in results if r["tempi"]["rerank"] is not None]),
            "retrieval_e_rerank": _latency_summary([r["tempi"]["totale_retrieval"] for r in results]),
        },
    }
    if mode == "full":
        answered = [r for r in results if r["esito_finale"] == "risposta"]
        answered_with_targets = [r for r in answered if r["ha_obiettivi"]]
        e2e = [r["tempi"]["e2e"] for r in results]
        summary["full"] = {
            "esito_finale_per_esito_atteso": {
                expected: _ratio(
                    sum(r["esito_finale_ok"] for r in results if r["esito_atteso"] == expected),
                    sum(r["esito_atteso"] == expected for r in results),
                )
                for expected in EXPECTED_OUTCOMES
            },
            "risposte_con_citazione_pertinente": _ratio(
                sum(r["citazione_pertinente"] for r in answered_with_targets), len(answered_with_targets)
            ),
            "citazioni_sintetiche": sum(r["citazione_sintetica"] for r in results),
            "passi_con_citazione": _ratio(
                sum(r.get("passi_con_citazione", 0) for r in answered), sum(r.get("n_passi", 0) for r in answered)
            ),
            "tentativi_scartati": {
                reason: sum(r.get("tentativi_scartati", {}).get(reason, 0) for r in results) for reason in REJECTION_REASONS
            },
            "domande_con_tentativi_scartati": sum(bool(r.get("tentativi_scartati")) for r in results),
            # Per ogni livello di affidabilità: risposte date con quel livello e quante erano corrette.
            "affidabilita": {
                level: _ratio(
                    sum(answer_correct(r) for r in answered if r.get("affidabilita") == level),
                    sum(r.get("affidabilita") == level for r in answered),
                )
                for level in CONFIDENCE_LEVELS
            },
            "risposte_con_avvisi_di_conformita": _ratio(sum(bool(r.get("avvisi_conformita")) for r in answered), len(answered)),
            "risposte_con_avvisi_di_grounding": _ratio(
                sum(bool(r.get("avvisi_grounding")) for r in answered), len(answered)
            ),
            "motivi_fallback": {
                reason: sum(r["motivo_fallback"] == reason for r in results) for reason in FALLBACK_REASONS
            },
            "latenze_s": {
                "ttft": _latency_summary([r["tempi"]["ttft"] for r in results if r["tempi"]["ttft"] is not None]),
                "generazione": _latency_summary(
                    [r["tempi"]["generazione"] for r in results if r["tempi"]["generazione"] is not None]
                ),
                "e2e": _latency_summary(e2e),
            },
            f"e2e_entro_{E2E_TARGET_SECONDS:g}s": _ratio(sum(t <= E2E_TARGET_SECONDS for t in e2e), len(e2e)),
        }
    return summary


# --- Ambiente, indice, metadati -------------------------------------------------


def configure_environment(args: argparse.Namespace) -> None:
    """Punta le impostazioni dell'app all'indice di valutazione. Va chiamata PRIMA di importare `app`."""
    index_dir = args.index_dir.resolve()
    os.environ["CHROMA_PERSIST_DIR"] = str(index_dir / "chroma")
    os.environ["SQLITE_DB_PATH"] = str(index_dir / "index.db")
    os.environ["IMAGES_DIR"] = str(index_dir / "images")
    if args.no_key_sequences:
        os.environ["ENABLE_KEY_SEQUENCE_DETECTION"] = "false"
    if args.no_ocr:
        os.environ["OCR_ENABLED"] = "false"


def ensure_index(args: argparse.Namespace, settings: Any) -> dict[str, Any]:
    """Costruisce l'indice di valutazione se manca (o se richiesto) e ritorna come è stato costruito."""
    index_dir: Path = args.index_dir.resolve()
    build_info_path = index_dir / _INDEX_MARKER
    from app.core.ingestion.pipeline import _PIPELINE_VERSION

    requested = {
        "sequenze_di_tasti": settings.enable_key_sequence_detection,
        "ocr": settings.ocr_enabled,
        "versione_pipeline": _PIPELINE_VERSION,
    }

    if args.rebuild_index and index_dir.exists():
        if not build_info_path.exists():
            sys.exit(f"{index_dir} non è un indice creato da questo script (manca {_INDEX_MARKER}): non lo cancello.")
        shutil.rmtree(index_dir)

    if build_info_path.exists():
        info = json.loads(build_info_path.read_text(encoding="utf-8"))
        if info.get("stato") != "completo":
            sys.exit(f"L'indice in {index_dir} è incompleto (costruzione interrotta): usa --rebuild-index.")
        if {k: info.get(k) for k in requested} != requested:
            print(
                f"ATTENZIONE: l'indice esistente è stato costruito con {info}, diverso dalle opzioni correnti "
                f"{requested}. Usa --rebuild-index per ricostruirlo.",
                file=sys.stderr,
            )
        return {**info, "costruito_ora": False}

    if settings.ocr_enabled and shutil.which(settings.tesseract_cmd or "tesseract") is None:
        sys.exit("Tesseract non trovato: installalo (brew install tesseract tesseract-lang) oppure usa --no-ocr.")

    from app.core.ingestion.pipeline import ingest_document

    print(f"Costruzione dell'indice di valutazione in {index_dir} ...", file=sys.stderr)
    # Il marcatore si scrive subito: se la costruzione si interrompe, --rebuild-index può ancora cancellare la cartella.
    index_dir.mkdir(parents=True, exist_ok=True)
    build_info_path.write_text(json.dumps({"stato": "in_costruzione"}), encoding="utf-8")
    start = time.perf_counter()
    result = ingest_document(args.pdf, doc_id=args.doc_id, doc_version=args.doc_version, settings=settings)
    info = {
        "stato": "completo",
        **requested,
        "pdf": str(args.pdf.relative_to(REPO_ROOT) if args.pdf.is_relative_to(REPO_ROOT) else args.pdf),
        "doc_id": args.doc_id,
        "doc_version": args.doc_version,
        "chunk_creati": result.chunks_created,
        "pagine_ocr": result.pages_ocr,
        "sequenze_di_tasti_non_applicate": result.rejected_key_sequences,
        "durata_s": round(time.perf_counter() - start, 1),
        "data": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    build_info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**info, "costruito_ora": True}


def _git(*cmd: str) -> str | None:
    try:
        return subprocess.run(["git", *cmd], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _cpu_name() -> str:
    if sys.platform == "darwin":
        try:
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.processor() or platform.machine()


def _package_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def run_metadata(args: argparse.Namespace, settings: Any, index_info: dict, n_chunks: int, set_version: int, n_questions: int) -> dict:
    setting_names = [
        "embedding_model", "reranker_model", "dense_top_k", "sparse_top_k", "rrf_k", "hybrid_top_n",
        "type_boost_factor", "rerank_top_k", "rerank_confidence_threshold", "chunk_confidence_margin",
        "chunk_confidence_floor", "grounding_min_similarity", "enable_key_sequence_detection", "ocr_enabled",
    ]
    if args.mode == "full":
        setting_names += ["ollama_model", "ollama_num_ctx", "generation_max_retries"]
    return {
        "data": datetime.now().astimezone().isoformat(timespec="seconds"),
        "modalita": args.mode,
        "etichetta": args.label,
        "git": {
            "commit": _git("rev-parse", "--short", "HEAD"),
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "modifiche_non_committate": bool(_git("status", "--porcelain", "--untracked-files=no")),
        },
        "ambiente": {
            "python": platform.python_version(),
            "piattaforma": platform.platform(),
            "cpu": _cpu_name(),
            "pacchetti": {
                name: _package_version(name)
                for name in ("chromadb", "sentence-transformers", "torch", "rank-bm25", "rapidfuzz", "ollama")
            },
        },
        "impostazioni": {name: getattr(settings, name) for name in setting_names},
        "indice": {**index_info, "chunk_indicizzati": n_chunks},
        "set_domande": {"file": str(args.questions), "versione": set_version, "domande": n_questions},
    }


# --- Esecuzione -------------------------------------------------------------------


def _rejections() -> dict[str, float]:
    from prometheus_client import REGISTRY

    return {r: REGISTRY.get_sample_value("rag_generation_rejected_total", {"reason": r}) or 0.0 for r in REJECTION_REASONS}


def _synthetic_citations() -> float:
    from prometheus_client import REGISTRY

    return REGISTRY.get_sample_value("rag_synthetic_citation_total") or 0.0


def _printed_page(metadata: dict, which: str) -> int:
    """Numero di pagina stampato (quello delle citazioni); per indici senza etichette, indice PDF + 1."""
    return metadata.get(f"page_label_{which}") or metadata.get(f"page_{which}", 0) + 1


def _target_spans(question: Question, all_chunks: list[Any]) -> list[tuple[str, int, int]]:
    return sorted(
        {
            (c.metadata.get("section_path"), _printed_page(c.metadata, "start"), _printed_page(c.metadata, "end"))
            for c in all_chunks
            if is_relevant(question, c)
        }
    )


def evaluate_question(question: Question, mode: str, settings: Any, spans: list[tuple[str, int, int]]) -> dict[str, Any]:
    from app.core.generation.rag_pipeline import (
        answer_query,
        retrieve_and_rank,
        select_generation_context,
    )
    from app.core.generation.prompt import source_ids

    start = time.perf_counter()
    retrieval = retrieve_and_rank(question.domanda, settings)
    retrieval_total = time.perf_counter() - start
    top = retrieval.ranked[0] if retrieval.ranked else None
    scored_context = select_generation_context(retrieval, settings) if retrieval.decision == "answer" else []
    context = [c for c, _ in scored_context]
    in_context = any(is_relevant(question, c) for c in context)
    decision_ok = retrieval_outcome_ok(question.esito_atteso, retrieval.decision)

    result: dict[str, Any] = {
        "id": question.id,
        "domanda": question.domanda,
        "categoria": question.categoria,
        "esito_atteso": question.esito_atteso,
        "ha_obiettivi": question.has_targets,
        "obiettivi": [{"sezione": s, "pagina_da": a, "pagina_a": b} for s, a, b in spans],
        "query_elaborata": retrieval.search_text,
        "decisione": retrieval.decision,
        "decisione_ok": decision_ok,
        "sezione_nel_contesto": in_context,
        "ok_prima_della_generazione": decision_ok and (question.esito_atteso != "risposta" or in_context),
        "contesto": [c.metadata.get("section_path") for c in context],
        "rank_ibrido": first_relevant_rank(question, retrieval.candidates) if question.has_targets else None,
        "rank_rerank": first_relevant_rank(question, [c for c, _ in retrieval.ranked]) if question.has_targets else None,
        "punteggio_top": round(top[1], 4) if top else None,
        "primi_3": [
            {"sezione": c.metadata.get("section_path"), "pagina": _printed_page(c.metadata, "start"), "punteggio": round(s, 4)}
            for c, s in retrieval.ranked[:3]
        ],
        "tempi": {
            "retrieval": retrieval.timing.retrieval_seconds,
            "rerank": retrieval.timing.rerank_seconds,
            "totale_retrieval": retrieval_total,
        },
    }
    if question.nota:
        result["nota"] = question.nota
    if question.risposta_attesa:
        result["risposta_attesa"] = question.risposta_attesa
    if mode != "full":
        return result

    synthetic_before, rejected_before = _synthetic_citations(), _rejections()
    answer = answer_query(question.domanda, settings)
    rejected_after = _rejections()
    reason = answer.fallback.reason if answer.fallback else None

    if answer.fallback is None:
        final = "risposta"
    elif reason == "disambiguation":
        final = "disambiguazione"
    else:
        final = "fallback"
    relevant_citation = any(
        c.section_title == section and page_from <= c.page <= page_to
        for c in answer.citations
        for section, page_from, page_to in spans
    )
    timing = answer.timing
    result.update(
        {
            "esito_finale": final,
            "esito_finale_ok": final == question.esito_atteso,
            "motivo_fallback": reason,
            "citazione_pertinente": relevant_citation,
            "citazione_sintetica": _synthetic_citations() > synthetic_before,
            "tentativi_scartati": {
                r: int(rejected_after[r] - rejected_before[r]) for r in REJECTION_REASONS if rejected_after[r] > rejected_before[r]
            },
            "risposta": answer.answer_text,
            "citazioni": [c.model_dump() for c in answer.citations],
            "forma": answer.form,
            "n_passi": len(answer.steps),
            "passi_con_citazione": sum(bool(s.citations) for s in answer.steps),
            "passi": [
                {
                    "tipo": s.kind,
                    "n": s.order,
                    "testo": s.instruction,
                    "fonti": [f"{c.section_title} (p.{c.page})" for c in s.citations],
                    "immagini": [img.image_id for img in s.images],
                }
                for s in answer.steps
            ]
            + [
                {"tipo": "avvertenza", "n": i, "testo": n.text, "fonti": [f"{n.citation.section_title} (p.{n.citation.page})"], "immagini": []}
                for i, n in enumerate((n for n in answer.compliance_notes if n.kind == "modello"), start=1)
            ],
            # Testo dei frammenti passati al modello, con le stesse etichette S1..Sn del prompt: serve al giudice
            "contesto_chunk": [
                {
                    "id": source_id,
                    "chunk_id": chunk.chunk_id,
                    "sezione": chunk.metadata.get("section_path"),
                    "tipo": chunk.metadata.get("chunk_type"),
                    "pagina_da": _printed_page(chunk.metadata, "start"),
                    "pagina_a": _printed_page(chunk.metadata, "end"),
                    "punteggio": round(score, 4),
                    "testo": chunk.text,
                }
                for source_id, (chunk, score) in zip(source_ids(len(scored_context)), scored_context)
            ],
            "avvisi_grounding": [note for s in answer.steps for note in s.grounding_notes],
            "immagini": [img.image_id for img in answer.images],
            "avviso_conformita": answer.compliance_warning,
            "avvisi_conformita": [n.text for n in answer.compliance_notes],
            "confidenza": answer.confidence,
            "affidabilita": answer.confidence_level,
        }
    )
    result["tempi"].update(
        {
            "ttft": timing.generation_ttft_seconds if timing else None,
            "generazione": timing.generation_seconds if timing else None,
            "e2e": timing.e2e_seconds if timing else None,
        }
    )
    return result


def _check_ollama(settings: Any) -> None:
    import ollama

    try:
        models = {m.model for m in ollama.Client(host=settings.ollama_host).list().models}
    except Exception as exc:  # noqa: BLE001 - qualunque errore di connessione va spiegato allo stesso modo
        sys.exit(f"Ollama non raggiungibile su {settings.ollama_host} ({exc}): avvialo prima della modalità full.")
    if settings.ollama_model not in models:
        sys.exit(f"Modello {settings.ollama_model} non presente in Ollama: esegui `ollama pull {settings.ollama_model}`.")


# --- Report -----------------------------------------------------------------------


def _fmt_ratio(r: dict[str, Any]) -> str:
    if not r["su"]:
        return "—"
    return f"{r['n']}/{r['su']} ({r['quota']:.0%})"


def _fmt_s(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def render_markdown(meta: dict, summary: dict, results: list[dict]) -> str:
    git = meta["git"]
    idx = meta["indice"]
    lines = [
        f"# Valutazione — modalità {meta['modalita']} — {meta['data']}",
        "",
        f"Commit `{git['commit']}` su `{git['branch']}`"
        + (" (con modifiche non committate)" if git["modifiche_non_committate"] else "")
        + f" · {summary['domande']} domande (set v{meta['set_domande']['versione']})"
        + f" · Python {meta['ambiente']['python']} · {meta['ambiente']['cpu']}",
        "",
        (
            f"Indice: `{idx.get('doc_id')}` v{idx.get('doc_version')}, {idx['chunk_indicizzati']} chunk · "
            f"sequenze di tasti: {'attive' if idx.get('sequenze_di_tasti') else 'disattivate'} · "
            f"OCR: {'attivo' if idx.get('ocr') else 'disattivato'}"
        ),
        "",
        "## Retrieval e reranking",
        "",
        "| Metrica | Valore |",
        "|---|---|",
        f"| Sezione attesa tra i candidati del retrieval ibrido | {_fmt_ratio(summary['recall@candidati'])} |",
        *(f"| hit@{k} dopo il reranking | {_fmt_ratio(summary[f'hit@{k}'])} |" for k in HIT_KS),
        f"| MRR | {summary['mrr']} |",
        f"| Risposta attesa: si procede e la sezione attesa arriva al modello | {_fmt_ratio(summary['risposta_possibile'])} |",
        f"| Domande con esito corretto prima della generazione (✓ nel dettaglio) | {_fmt_ratio(summary['ok_prima_della_generazione'])} |",
        f"| Fallback indebiti (risposta attesa, decisione diversa) | {summary['fallback_indebiti']} |",
        f"| Domande fuori ambito che proseguono alla generazione | {summary['procede_su_fuori_ambito']} |",
        "",
        "| Esito atteso | Decisione coerente prima della generazione |",
        "|---|---|",
        *(f"| {k} | {_fmt_ratio(v)} |" for k, v in summary["decisione_per_esito_atteso"].items()),
        "",
        "| Latenza (s) | p50 | p95 | max |",
        "|---|---|---|---|",
        *(
            f"| {name} | {_fmt_s(v['p50'])} | {_fmt_s(v['p95'])} | {_fmt_s(v['max'])} |"
            for name, v in summary["latenze_s"].items()
        ),
    ]
    if "full" in summary:
        full = summary["full"]
        lines += [
            "",
            "## Risposta completa (con LLM)",
            "",
            "| Esito atteso | Esito finale coerente |",
            "|---|---|",
            *(f"| {k} | {_fmt_ratio(v)} |" for k, v in full["esito_finale_per_esito_atteso"].items()),
            "",
            f"- Risposte con almeno una citazione pertinente: {_fmt_ratio(full['risposte_con_citazione_pertinente'])}",
            f"- Citazioni sintetiche: {full['citazioni_sintetiche']}",
            f"- Passi con almeno una citazione: {_fmt_ratio(full['passi_con_citazione'])}",
            (
                f"- Tentativi scartati e rigenerati: {', '.join(f'{k}={v}' for k, v in full['tentativi_scartati'].items())} "
                f"(in {full['domande_con_tentativi_scartati']} domande)"
            ),
            f"- Risposte con avvisi di grounding (somiglianza bassa): {_fmt_ratio(full['risposte_con_avvisi_di_grounding'])}",
            f"- Risposte con avvertenze di conformità: {_fmt_ratio(full['risposte_con_avvisi_di_conformita'])}",
            (
                "- Affidabilità (risposte corrette, cioè attese e con citazione pertinente / risposte date con quel livello): "
                + ", ".join(f"{k} {_fmt_ratio(v)}" for k, v in full["affidabilita"].items())
            ),
            f"- Motivi di fallback: {', '.join(f'{k}={v}' for k, v in full['motivi_fallback'].items())}",
            f"- E2E entro {E2E_TARGET_SECONDS:g} s: {_fmt_ratio(full[f'e2e_entro_{E2E_TARGET_SECONDS:g}s'])}",
            "",
            "| Latenza (s) | p50 | p95 | max |",
            "|---|---|---|---|",
            *(
                f"| {name} | {_fmt_s(v['p50'])} | {_fmt_s(v['p95'])} | {_fmt_s(v['max'])} |"
                for name, v in full["latenze_s"].items()
            ),
        ]
    lines += [
        "",
        "## Dettaglio per domanda",
        "",
        "| | id | domanda | atteso | decisione | rank ibrido | rank rerank | al modello | primo risultato | punteggio |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        ok = r["esito_finale_ok"] if "esito_finale_ok" in r else r["ok_prima_della_generazione"]
        reaches_model = ("sì" if r["sezione_nel_contesto"] else "no") if r["decisione"] == "answer" and r["ha_obiettivi"] else "—"
        first = r["primi_3"][0]["sezione"] if r["primi_3"] else "—"
        rewritten = f" → _{r['query_elaborata']}_" if r["query_elaborata"] != r["domanda"] else ""
        lines.append(
            f"| {'✓' if ok else '✗'} | {r['id']} | {r['domanda']}{rewritten} | {r['esito_atteso']} | "
            f"{r['decisione']}{' / ' + r['esito_finale'] if 'esito_finale' in r else ''} | "
            f"{r['rank_ibrido'] or '—'} | {r['rank_rerank'] or '—'} | {reaches_model} | {first} | "
            f"{_fmt_s(r['punteggio_top'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Valutazione del sistema RAG su un set di domande annotate.")
    parser.add_argument("--mode", choices=("retrieval", "full"), default="retrieval")
    parser.add_argument("--questions", type=Path, default=REPO_ROOT / "eval" / "questions.yaml")
    parser.add_argument("--index-dir", type=Path, default=REPO_ROOT / "eval" / ".index")
    parser.add_argument("--rebuild-index", action="store_true", help="ricostruisce l'indice di valutazione da zero")
    parser.add_argument("--pdf", type=Path, default=REPO_ROOT / "app" / "data" / "printf-manuale.pdf")
    parser.add_argument("--doc-id", default="printf")
    parser.add_argument("--doc-version", default="1")
    parser.add_argument("--no-key-sequences", action="store_true", help="indicizza senza il modello di visione")
    parser.add_argument("--no-ocr", action="store_true", help="indicizza senza Tesseract (pagine scannerizzate vuote)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "eval" / "results")
    parser.add_argument("--label", default=None, help="suffisso per il nome dei file di risultato")
    parser.add_argument("--only", nargs="+", metavar="ID", help="solo queste domande (per prove rapide: le metriche aggregate sono su di esse)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_version, questions = load_questions(args.questions)
    if args.only:
        unknown = sorted(set(args.only) - {q.id for q in questions})
        if unknown:
            sys.exit(f"Domande sconosciute in --only: {unknown}")
        questions = [q for q in questions if q.id in args.only]
    configure_environment(args)

    from app.core.config import get_settings
    from app.core.generation.rag_pipeline import answer_query, retrieve_and_rank
    from app.core.ingestion.indexing import get_chroma_collection
    from app.core.retrieval.hybrid_retrieval import RetrievedChunk, deserialize_metadata

    settings = get_settings()
    # Il log degli eventi dell'app va accanto a .json/.md, non a stdout
    stem = f"{datetime.now().astimezone():%Y-%m-%d_%H%M}_{args.mode}" + (f"_{args.label}" if args.label else "")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    from app.core.observability.logging import configure_logging

    configure_logging(log_file=args.out_dir / f"{stem}.events.jsonl", to_stdout=False)
    if args.mode == "full":
        _check_ollama(settings)
    index_info = ensure_index(args, settings)

    got = get_chroma_collection(settings).get(include=["documents", "metadatas"])
    all_chunks = [
        RetrievedChunk(chunk_id=cid, text=text, metadata=deserialize_metadata(meta), score=0.0)
        for cid, text, meta in zip(got["ids"], got["documents"], got["metadatas"])
    ]
    spans = {q.id: _target_spans(q, all_chunks) for q in questions}
    unresolved = [q.id for q in questions if q.has_targets and not spans[q.id]]
    if unresolved:
        sys.exit(f"Obiettivi non trovati nell'indice per: {unresolved}. Correggi eval/questions.yaml.")

    # Riscaldamento misurato a parte, fuori dalle statistiche: modelli dell'app e, in modalità full, l'LLM
    from app.core.observability.warmup import preload_models

    warmup_start = time.perf_counter()
    preload_models()
    retrieve_and_rank(WARMUP_QUESTION, settings)
    if args.mode == "full":
        answer_query(WARMUP_QUESTION, settings)
    index_info["riscaldamento_s"] = round(time.perf_counter() - warmup_start, 2)

    results = []
    for i, question in enumerate(questions, start=1):
        results.append(evaluate_question(question, args.mode, settings, spans[question.id]))
        print(f"[{i}/{len(questions)}] {question.id} {results[-1]['decisione']}", file=sys.stderr)

    summary = aggregate(results, args.mode)
    meta = run_metadata(args, settings, index_info, len(all_chunks), set_version, len(questions))

    json_path = args.out_dir / f"{stem}.json"
    md_path = args.out_dir / f"{stem}.md"
    json_path.write_text(
        json.dumps({"metadati": meta, "riepilogo": summary, "risultati": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(render_markdown(meta, summary, results), encoding="utf-8")
    def shown(path: Path) -> Path:
        resolved = path.resolve()
        return resolved.relative_to(REPO_ROOT) if resolved.is_relative_to(REPO_ROOT) else resolved

    print(f"\nRisultati: {shown(json_path)} e {shown(md_path)}")
    for k in HIT_KS:
        print(f"hit@{k}: {_fmt_ratio(summary[f'hit@{k}'])}")
    print(f"MRR: {summary['mrr']} · fallback indebiti: {summary['fallback_indebiti']}")


if __name__ == "__main__":
    main()
