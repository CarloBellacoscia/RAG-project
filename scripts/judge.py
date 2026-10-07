"""Giudice LLM sul contenuto delle risposte di una corsa `scripts/evaluate.py --mode full` (non rigenera nulla).

Due punteggi 0-2 per risposta, da due giudizi indipendenti (prompt in `judge_prompts.py`): **grounding** (fedeltà ai
frammenti ricevuti; non vede la risposta attesa) e **risposta attesa** (contiene ciò che la risposta attesa di
`eval/risposte_attesa.yaml` richiede; non vede i frammenti). Una risposta è corretta se la somma fa almeno
`CORRECT_MIN_TOTAL` (3 su 4). Il giudice è un modello e sbaglia: i punteggi bassi si rileggono contro il manuale.

Se la corsa non ha `contesto_chunk` o la domanda non ha risposta attesa, il giudizio mancante è segnalato; le domande
senza risposta data non si giudicano.

Uso:
    python scripts/judge.py eval/results/<corsa>.json --dry-run
    python scripts/judge.py eval/results/<corsa>.json --only q04 q08 q30
    python scripts/judge.py eval/results/<corsa>.json --runs 3       # punteggio più frequente, per il rumore
    python scripts/judge.py eval/results/<corsa>.json --judge cloud  # solo su richiesta: il testo esce dalla macchina

Prima del giudice locale: RAM libera >= 5 GB e un solo modello in `ollama ps`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
for path in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import evaluate  # noqa: E402  (scripts/evaluate.py)
import judge_prompts as prompts  # noqa: E402
from judge_llm import CloudJudge, Judge, JudgeError, LocalJudge  # noqa: E402

CONFIDENCE_LEVELS = evaluate.CONFIDENCE_LEVELS
NO_REFERENCE = "manca risposta_attesa"
JUDGE_MAX_TOKENS = 2000  # punteggio, due liste e motivazione; con 1200 il 9B non chiudeva il JSON su q08
FIRST_RAW_FORMAT = 6  # i giudizi grezzi delle versioni precedenti hanno un'altra forma: non si ricalcolano
CORRECT_MIN_TOTAL = 3  # una risposta è corretta se grounding + risposta attesa fanno almeno 3 punti su 4


# --- Metriche (funzioni pure, testate in tests/test_judge.py) ------------------------------------


def _score(value: Any) -> int:
    """Il punteggio 0-2 del giudice; `ValueError` se manca o è fuori scala (il giudizio non è interpretabile)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value or int(value) not in prompts.SCORES:
        raise ValueError(f"punteggio mancante o fuori scala: {value!r}")
    return int(value)


def _items(values: Any) -> list[str]:
    """Le voci non vuote di una lista del giudice."""
    return [str(v).strip() for v in values or [] if str(v).strip()]


def grounding_metrics(judgment: dict[str, Any]) -> dict[str, Any]:
    """Il giudizio di fedeltà ai frammenti, ripulito: punteggio 0-2, affermazioni non sostenute, motivazione."""
    return {
        "punteggio": _score(judgment.get("punteggio")),
        "non_sostenute": _items(judgment.get("non_sostenute")),
        "motivazione": str(judgment.get("motivazione") or "").strip(),
    }


def truth_metrics(judgment: dict[str, Any]) -> dict[str, Any]:
    """Il giudizio di fedeltà alla risposta attesa, ripulito: punteggio 0-2, elementi mancanti, errori, motivazione."""
    return {
        "punteggio": _score(judgment.get("punteggio")),
        "mancanti": _items(judgment.get("mancanti")),
        "errori": _items(judgment.get("errori")),
        "motivazione": str(judgment.get("motivazione") or "").strip(),
    }


def combine_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Un solo giudizio da più esecuzioni: il punteggio più frequente (a pari merito il più basso) con le liste
    di un'esecuzione che l'ha dato; `punteggi` li conserva tutti, `stabile` dice se coincidono."""
    if len(runs) == 1:
        return {**runs[0], "stabile": True}
    scores = [run["punteggio"] for run in runs]
    counts = Counter(scores).most_common()
    best = max(count for _, count in counts)
    chosen = min(score for score, count in counts if count == best)
    representative = next(run for run in runs if run["punteggio"] == chosen)
    return {**representative, "punteggi": scores, "stabile": len(set(scores)) == 1}


# --- Aggregazione ------------------------------------------------------------------------------


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def _score_summary(scores: list[int]) -> dict[str, Any]:
    return {
        "media": _mean(scores),
        "distribuzione": {str(k): sum(s == k for s in scores) for k in prompts.SCORES},
        "pieni": evaluate._ratio(sum(s == 2 for s in scores), len(scores)),
    }


def total_score(record: dict[str, Any]) -> int | None:
    """Grounding + risposta attesa (0-4), solo se la risposta ha entrambi i giudizi."""
    if not (record.get("grounding") and record.get("verita")):
        return None
    return record["grounding"]["punteggio"] + record["verita"]["punteggio"]


def is_correct(record: dict[str, Any]) -> bool | None:
    total = total_score(record)
    return None if total is None else total >= CORRECT_MIN_TOTAL


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Riepilogo di una corsa a partire dai record per domanda (vedi `judge_question`)."""
    g = [r["grounding"] for r in records if r.get("grounding")]
    t = [r["verita"] for r in records if r.get("verita")]
    judged = [r for r in records if r.get("grounding") or r.get("verita")]
    missed = [r["id"] for r in records if r.get("mancata_risposta")]

    def by_key(key: str, values: list[str]) -> dict[str, Any]:
        out = {}
        for value in values:
            group = [r for r in judged if r.get(key) == value]
            if not group:
                continue
            truths = [r["verita"]["punteggio"] for r in group if r.get("verita")]
            verdicts = [is_correct(r) for r in group if is_correct(r) is not None]
            out[value] = {
                "domande": len(group),
                "corrette": evaluate._ratio(sum(verdicts), len(verdicts)),
                "attesa_media": _mean(truths),
                "attesa_piena": evaluate._ratio(sum(s == 2 for s in truths), len(truths)),
                "grounding_medio": _mean([r["grounding"]["punteggio"] for r in group if r.get("grounding")]),
            }
        return out

    truth_scores = [x["punteggio"] for x in t]
    both = [r for r in records if is_correct(r) is not None]
    correct = sum(is_correct(r) for r in both)
    return {
        "domande_nel_file": len(records),
        "corrette": {
            "soglia": CORRECT_MIN_TOTAL,
            **evaluate._ratio(correct, len(both)),
            "con_mancate_risposte": evaluate._ratio(correct, len(both) + len(missed)),
            "non_corrette": [r["id"] for r in both if not is_correct(r)],
        },
        "grounding": {
            "domande_giudicate": len(g),
            **_score_summary([x["punteggio"] for x in g]),
            "con_affermazioni_non_sostenute": evaluate._ratio(sum(bool(x["non_sostenute"]) for x in g), len(g)),
        },
        "verita": {
            "domande_giudicate": len(t),
            **_score_summary(truth_scores),
            "con_mancanti": evaluate._ratio(sum(bool(x["mancanti"]) for x in t), len(t)),
            "con_errori": evaluate._ratio(sum(bool(x["errori"]) for x in t), len(t)),
            "mancate_risposte": missed,
            "media_con_mancate_risposte": _mean(truth_scores + [0] * len(missed)),
        },
        "per_categoria": by_key("categoria", sorted({r["categoria"] for r in judged})),
        "per_affidabilita": by_key("affidabilita", list(CONFIDENCE_LEVELS)),
        "instabili": [r["id"] for r in records if not r.get("stabile", True)],
        "errori": {r["id"]: r["errori"] for r in records if r.get("errori")},
    }


# --- Esecuzione --------------------------------------------------------------------------------


def judgeable(result: dict[str, Any]) -> str | None:
    """`None` se c'è un contenuto da giudicare, altrimenti il motivo."""
    if result.get("esito_atteso") != "risposta":
        return f"esito atteso {result.get('esito_atteso')}: nessun contenuto da giudicare"
    if result.get("esito_finale") != "risposta":
        return f"nessuna risposta data (esito finale {result.get('esito_finale')})"
    if not result.get("passi"):
        return "la risposta non ha blocchi"
    return None


def judge_question(
    result: dict[str, Any],
    expected: dict[str, Any] | None,
    note: str | None,
    judge: Judge,
    grounding: bool,
    truth: bool,
    runs: int,
) -> dict[str, Any]:
    """Giudica una domanda; gli errori del giudice sono registrati nel record, non interrompono la corsa."""
    record: dict[str, Any] = {
        "id": result["id"],
        "categoria": result["categoria"],
        "esito_atteso": result["esito_atteso"],
        "esito_finale": result.get("esito_finale"),
        "affidabilita": result.get("affidabilita"),
        "grounding": None,
        "verita": None,
        "stabile": True,
        "errori": {},
        "grezzo": {},
    }
    if result.get("esito_atteso") == "risposta" and result.get("esito_finale") != "risposta":
        record["mancata_risposta"] = bool(expected)
    reason = judgeable(result)
    if reason:
        record["non_giudicata"] = reason
        return record

    if expected:
        record["hash_riferimento"] = reference_hash(expected)  # per accorgersi, in --rescore, che il riferimento è cambiato
    if grounding:
        if not result.get("contesto_chunk"):
            record["errori"]["grounding"] = "manca contesto_chunk (rilancia evaluate.py --mode full)"
        else:
            prompt = prompts.grounding_user_prompt(result)
            _run_judgment(
                record, "grounding", runs,
                call=lambda: judge.complete_json(prompts.GROUNDING_SYSTEM, prompt, prompts.GROUNDING_SCHEMA, max_tokens=JUDGE_MAX_TOKENS),
                metrics=grounding_metrics,
            )
    if truth:
        if not expected:
            record["errori"]["verita"] = NO_REFERENCE
        else:
            prompt = prompts.truth_user_prompt(result, expected, note)
            _run_judgment(
                record, "verita", runs,
                call=lambda: judge.complete_json(prompts.TRUTH_SYSTEM, prompt, prompts.TRUTH_SCHEMA, max_tokens=JUDGE_MAX_TOKENS),
                metrics=truth_metrics,
            )
    return record


def reference_hash(expected: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(expected, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def rescore_record(record: dict[str, Any], expected: dict[str, Any] | None) -> dict[str, Any]:
    """Ricalcola le metriche di un record dai giudizi grezzi salvati, senza richiamare il giudice.

    Se la risposta attesa è cambiata dopo il giudizio, quel giudizio si scarta e va rifatto.
    """
    new = {k: v for k, v in record.items() if k not in ("grounding", "verita", "grezzo", "errori", "stabile")}
    new.update(grounding=None, verita=None, grezzo={}, errori={}, stabile=True)
    for name, metrics in (("grounding", grounding_metrics), ("verita", truth_metrics)):
        raws = (record.get("grezzo") or {}).get(name)
        if not raws:
            if (record.get("errori") or {}).get(name):
                new["errori"][name] = record["errori"][name]
            continue
        new["grezzo"][name] = raws  # i giudizi grezzi non si perdono mai, nemmeno se le metriche si scartano
        stored = record.get("hash_riferimento")
        if name == "verita" and (not expected or (stored is not None and stored != reference_hash(expected))):
            new["errori"][name] = "il riferimento è cambiato dopo il giudizio: rigiudica senza --rescore"
            continue
        replay = iter(raws)
        _run_judgment(new, name, len(raws), call=lambda: next(replay), metrics=metrics)
    return new


def _run_judgment(record: dict[str, Any], name: str, runs: int, call: Any, metrics: Any) -> None:
    raw_runs: list[dict[str, Any]] = []
    run_metrics: list[dict[str, Any]] = []
    try:
        for _ in range(runs):
            raw = call()
            raw_runs.append(raw)
            run_metrics.append(metrics(raw))
    except JudgeError as exc:
        record["errori"][name] = str(exc)
        return
    except (KeyError, TypeError, ValueError) as exc:  # JSON conforme allo schema ma con contenuto inatteso
        record["errori"][name] = f"giudizio non interpretabile ({type(exc).__name__}: {exc})"
        return
    record["grezzo"][name] = raw_runs
    combined = combine_runs(run_metrics)
    stable = combined.pop("stabile")
    record["stabile"] = record["stabile"] and stable
    record[name] = combined


# --- Report ------------------------------------------------------------------------------------


def _cell(text: str) -> str:
    """Testo intero per una cella di tabella markdown: su una riga e senza barre verticali."""
    return " ".join(str(text).split()).replace("|", "/")


def render_markdown(meta: dict[str, Any], summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    g, t = summary["grounding"], summary["verita"]
    fmt = evaluate._fmt_ratio

    def dist(part: dict[str, Any]) -> str:
        d = part["distribuzione"]
        return f"{part['media']} (0: {d['0']}, 1: {d['1']}, 2: {d['2']})"

    lines = [
        f"# Giudizio del contenuto — {meta['file_giudicato']}",
        "",
        f"Giudice `{meta['giudice']}` (prompt v{meta['versione_giudice']}) · {meta['runs']} esecuzion{'e' if meta['runs'] == 1 else 'i'} "
        f"per giudizio · {summary['domande_nel_file']} domande nel file · {meta['data']}",
    ]
    if meta.get("avvisi"):
        lines += ["", *[f"> ATTENZIONE: {a}" for a in meta["avvisi"]]]
    lines += [
        "",
        "Due punteggi 0-2 per risposta: **grounding** (fedeltà ai frammenti ricevuti) e **risposta attesa** (contiene, nella "
        "sostanza, ciò che la risposta attesa richiede).",
        "",
        f"**Risposte corrette** (grounding + risposta attesa ≥ {summary['corrette']['soglia']} su 4): "
        f"{fmt(summary['corrette'])}; contando come errate le mancate risposte: {fmt(summary['corrette']['con_mancate_risposte'])}. "
        f"Non corrette: {', '.join(summary['corrette']['non_corrette']) or 'nessuna'}.",
        "",
        "| Metrica | Grounding | Risposta attesa |",
        "|---|---|---|",
        f"| Risposte giudicate | {g['domande_giudicate']} | {t['domande_giudicate']} |",
        f"| Punteggio medio (0-2) | {dist(g)} | {dist(t)} |",
        f"| Risposte con punteggio pieno (2) | {fmt(g['pieni'])} | {fmt(t['pieni'])} |",
        f"| Con affermazioni non nei frammenti | {fmt(g['con_affermazioni_non_sostenute'])} | — |",
        f"| Con passi o fatti mancanti | — | {fmt(t['con_mancanti'])} |",
        f"| Con errori rispetto alla risposta attesa | — | {fmt(t['con_errori'])} |",
        f"| Domande con risposta attesa ma non risposte | — | {', '.join(t['mancate_risposte']) or 'nessuna'} |",
        f"| Media contando le mancate risposte come 0 | — | {t['media_con_mancate_risposte']} |",
    ]
    for title, key in (("Per livello di affidabilità mostrato", "per_affidabilita"), ("Per categoria", "per_categoria")):
        if summary[key]:
            lines += ["", f"### {title}", "", "| Gruppo | Risposte | Corrette | Grounding medio | Risposta attesa media | Attesa piena |", "|---|---|---|---|---|---|"]
            lines += [
                f"| {name} | {v['domande']} | {fmt(v['corrette'])} | {v['grounding_medio']} | {v['attesa_media']} | {fmt(v['attesa_piena'])} |"
                for name, v in summary[key].items()
            ]
    if summary["instabili"]:
        lines += ["", f"Giudizi instabili tra le esecuzioni: {', '.join(summary['instabili'])}"]
    no_reference = [qid for qid, errs in summary["errori"].items() if errs == {"verita": NO_REFERENCE}]
    failed = {qid: errs for qid, errs in summary["errori"].items() if qid not in no_reference}
    if no_reference:
        lines += ["", f"Senza `risposta_attesa` (nessun confronto): {len(no_reference)} domande — {', '.join(no_reference)}"]
    if failed:
        lines += ["", "### Giudizi non riusciti", ""] + [f"- {qid}: {errs}" for qid, errs in failed.items()]

    lines += ["", "## Dettaglio per domanda", "", "| id | grounding | attesa | corretta | note |", "|---|---|---|---|---|"]
    for r in records:
        gr, tr = r.get("grounding"), r.get("verita")
        errors = "; ".join(f"{k}: {v}" for k, v in r.get("errori", {}).items())
        if not gr and not tr:
            lines.append(f"| {r['id']} | — | — | — | {_cell(r.get('non_giudicata') or errors or '—')} |")
            continue
        notes = [errors] if errors else []
        if not r.get("stabile", True):
            notes.append("instabile")
        if tr and tr["motivazione"]:
            notes.append(tr["motivazione"])
        verdict = {True: "sì", False: "no", None: "—"}[is_correct(r)]
        lines.append(f"| {r['id']} | {gr['punteggio'] if gr else '—'} | {tr['punteggio'] if tr else '—'} | {verdict} | {_cell('; '.join(notes))} |")

    problems = [r for r in records if (r.get("verita") and r["verita"]["punteggio"] < 2) or (r.get("grounding") and r["grounding"]["punteggio"] < 2)]
    if problems:
        lines += ["", "## Da rivedere (un punteggio sotto 2)", ""]
        for r in problems:
            lines.append(f"### {r['id']}")
            if r.get("grounding") and r["grounding"]["punteggio"] < 2:
                gr = r["grounding"]
                lines.append(f"- grounding {gr['punteggio']}: {gr['motivazione']}")
                lines += [f"  - non nei frammenti: {x}" for x in gr["non_sostenute"]]
            if r.get("verita") and r["verita"]["punteggio"] < 2:
                tr = r["verita"]
                lines.append(f"- risposta attesa {tr['punteggio']}: {tr['motivazione']}")
                lines += [f"  - manca: {x}" for x in tr["mancanti"]]
                lines += [f"  - errore: {x}" for x in tr["errori"]]
            lines.append("")
    lines.append("")
    return "\n".join(lines)


def _headline(summary: dict[str, Any]) -> str:
    c = summary["corrette"]
    return (
        f"corrette {c['n']}/{c['su']} (somma >= {c['soglia']}) · grounding medio {summary['grounding']['media']} · "
        f"risposta attesa media {summary['verita']['media']}"
    )


# --- CLI ---------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Giudici LLM sul contenuto delle risposte di una corsa di evaluate.py --mode full.")
    parser.add_argument("results", type=Path, help="eval/results/<corsa>.json prodotto da evaluate.py --mode full")
    parser.add_argument("--judge", choices=("local", "cloud"), default="local", help="cloud: API Claude, il testo esce dalla macchina")
    parser.add_argument("--model", default=None, help="modello del giudice (locale: JUDGE_MODEL o qwen2.5:7b; cloud: claude-opus-5-5)")
    parser.add_argument("--num-ctx", type=int, default=None, help="contesto del giudice locale (default 12288)")
    parser.add_argument("--only", nargs="+", metavar="ID", help="solo queste domande")
    parser.add_argument("--skip-grounding", action="store_true")
    parser.add_argument("--skip-truth", action="store_true")
    parser.add_argument("--runs", type=int, default=1, help="esecuzioni per giudizio (punteggio più frequente): misura il rumore del giudice")
    parser.add_argument("--questions", type=Path, default=REPO_ROOT / "eval" / "questions.yaml", help="fonte di risposta_attesa")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: la cartella del file giudicato")
    parser.add_argument("--dry-run", action="store_true", help="conta i giudizi e stima la dimensione dei prompt, senza chiamare il giudice")
    parser.add_argument("--resume", action="store_true", help="riprende una corsa interrotta dal suo file .checkpoint.jsonl")
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="`results` è un file .judge-*.json: ricalcola le metriche dai giudizi grezzi salvati, senza richiamare il giudice",
    )
    return parser.parse_args(argv)


def rescore_file(args: argparse.Namespace, expected_of: Any) -> None:
    """Riscrive un file `.judge-*.json` con le metriche ricalcolate dai giudizi grezzi."""
    judged = json.loads(args.results.read_text(encoding="utf-8"))
    raw_version = judged["metadati"].get("giudizi_grezzi_da_versione", judged["metadati"]["versione_giudice"])
    if int(raw_version) < FIRST_RAW_FORMAT:
        sys.exit(f"Giudizi grezzi della versione {raw_version}: la forma è cambiata nella v{FIRST_RAW_FORMAT}, rigiudica la corsa.")
    run_file = args.results.parent / judged["metadati"]["file_giudicato"]
    by_id = {r["id"]: r for r in json.loads(run_file.read_text(encoding="utf-8"))["risultati"]}
    records = [rescore_record(r, expected_of(by_id[r["id"]])) if r["id"] in by_id else r for r in judged["risultati"]]
    if args.only:
        records = [r for r in records if r["id"] in args.only]
    meta = {
        **judged["metadati"],
        "rivalutato": datetime.now().astimezone().isoformat(timespec="seconds"),
        "giudizi_grezzi_da_versione": raw_version,
        "versione_giudice": prompts.JUDGE_VERSION,
        "avvisi": [*judged["metadati"].get("avvisi", []), "metriche ricalcolate dai giudizi grezzi (--rescore)"],
    }
    summary = aggregate(records)
    out_dir = args.out_dir or args.results.parent
    (out_dir / args.results.name).write_text(
        json.dumps({"metadati": meta, "riepilogo": summary, "risultati": records}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = out_dir / args.results.name.replace(".json", ".md")
    md.write_text(render_markdown(meta, summary, records), encoding="utf-8")
    print(f"Ricalcolato: {md}")
    print(_headline(summary))


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.runs < 1:
        sys.exit("--runs deve essere >= 1")
    if args.rescore:
        _, questions = evaluate.load_questions(args.questions)
        by_question = {q.id: q for q in questions}
        rescore_file(args, lambda r: (by_question[r["id"]].risposta_attesa if r["id"] in by_question else None) or r.get("risposta_attesa"))
        return
    data = json.loads(args.results.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = data["risultati"]
    if not any("esito_finale" in r for r in results):
        sys.exit(f"{args.results.name} non è una corsa --mode full (manca l'esito finale).")
    if args.only:
        unknown = sorted(set(args.only) - {r["id"] for r in results})
        if unknown:
            sys.exit(f"Domande non presenti nel file: {unknown}")
        results = [r for r in results if r["id"] in args.only]

    _, questions = evaluate.load_questions(args.questions)
    by_id = {q.id: q for q in questions}

    def expected_of(result: dict[str, Any]) -> dict[str, Any] | None:
        question = by_id.get(result["id"])
        return (question.risposta_attesa if question else None) or result.get("risposta_attesa")

    def note_of(result: dict[str, Any]) -> str | None:
        question = by_id.get(result["id"])
        return (question.nota if question else None) or result.get("nota")

    run_grounding, run_truth = not args.skip_grounding, not args.skip_truth
    if args.dry_run:
        n_ground = n_truth = chars = 0
        for r in results:
            if judgeable(r):
                continue
            if run_grounding and r.get("contesto_chunk"):
                n_ground += 1
                chars += len(prompts.GROUNDING_SYSTEM) + len(prompts.grounding_user_prompt(r))
            expected = expected_of(r)
            if run_truth and expected:
                n_truth += 1
                chars += len(prompts.TRUTH_SYSTEM) + len(prompts.truth_user_prompt(r, expected, note_of(r)))
        print(f"Giudizi di grounding: {n_ground} · di risposta attesa: {n_truth} · esecuzioni: {args.runs}")
        print(f"Chiamate al giudice: {(n_ground + n_truth) * args.runs} · prompt totale ~{chars * args.runs // 3:,} token (stima 3 car/token)")
        return

    # Le impostazioni dell'app servono solo per l'indirizzo di Ollama.
    from app.core.config import get_settings

    settings = get_settings()
    judge: Judge
    if args.judge == "cloud":
        judge = CloudJudge(model=args.model) if args.model else CloudJudge()
    else:
        judge = LocalJudge.from_settings(settings, args.model, args.num_ctx)
    try:
        judge.check_available()
    except JudgeError as exc:
        sys.exit(str(exc))

    warnings: list[str] = []
    generator = (data.get("metadati", {}).get("impostazioni", {}) or {}).get("ollama_model")
    if generator and judge.name == f"ollama:{generator}":
        warnings.append(f"il giudice è lo stesso modello che ha generato le risposte ({generator}): rischio di auto-preferenza")
    if args.judge == "cloud":
        warnings.append("giudice cloud: il testo del manuale e delle risposte è stato inviato all'API")

    out_dir = args.out_dir or args.results.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", judge.name.lower()).strip("-")
    partial = bool(args.only or args.skip_grounding or args.skip_truth)  # una corsa parziale non deve sovrascrivere quella completa
    stem = f"{args.results.stem}.judge-{slug}" + ("-parziale" if partial else "")

    # Salvataggio incrementale: una corsa interrotta si riprende con --resume senza rifare le domande giudicate.
    checkpoint = out_dir / f"{stem}.checkpoint.jsonl"
    header = {"giudice": judge.name, "versione_giudice": prompts.JUDGE_VERSION, "runs": args.runs}
    done: dict[str, dict[str, Any]] = {}
    if args.resume and checkpoint.exists():
        lines = [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines or lines[0] != header:
            sys.exit(f"{checkpoint.name} è di un'altra corsa (giudice, versione o --runs diversi): toglilo o rilancia senza --resume.")
        done = {r["id"]: r for r in lines[1:]}
    else:
        checkpoint.write_text(json.dumps(header, ensure_ascii=False) + "\n", encoding="utf-8")

    start = time.perf_counter()
    records = []
    for i, result in enumerate(results, start=1):
        if result["id"] in done:
            records.append(done[result["id"]])
            print(f"[{i}/{len(results)}] {result['id']} già giudicata (checkpoint)", file=sys.stderr, flush=True)
            continue
        records.append(judge_question(result, expected_of(result), note_of(result), judge, run_grounding, run_truth, args.runs))
        r = records[-1]
        with checkpoint.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        status = r.get("non_giudicata") or ("errore" if r["errori"] and not (r["grounding"] or r["verita"]) else "ok")
        print(f"[{i}/{len(results)}] {result['id']} {status}", file=sys.stderr, flush=True)

    summary = aggregate(records)
    meta = {
        "data": datetime.now().astimezone().isoformat(timespec="seconds"),
        "file_giudicato": args.results.name,
        "giudice": judge.name,
        "versione_giudice": prompts.JUDGE_VERSION,
        "runs": args.runs,
        "durata_s": round(time.perf_counter() - start, 1),
        "set_domande": str(args.questions),
        "avvisi": warnings,
    }
    (out_dir / f"{stem}.json").write_text(
        json.dumps({"metadati": meta, "riepilogo": summary, "risultati": records}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / f"{stem}.md").write_text(render_markdown(meta, summary, records), encoding="utf-8")
    checkpoint.unlink(missing_ok=True)  # la corsa è completa: il checkpoint non serve più
    print(f"\nGiudizio: {out_dir / (stem + '.md')}")
    print(_headline(summary))


if __name__ == "__main__":
    main()
