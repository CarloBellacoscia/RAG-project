"""Ispeziona la generazione su domande dell'eval: contesto, prompt e risposta grezza del modello.

Serve a capire perché il modello dichiara "assente" (`model_fallback`) o viene scartato dal
controllo (`ungrounded`) su frammenti con punteggio di rerank alto. Usa l'indice di valutazione
(`eval/.index`), gli stessi `retrieve_and_rank` e `select_generation_context` di produzione e le
stesse opzioni Ollama di `ollama_client.generate_answer`, ma senza il controllo né i tentativi:
mostra ciò che il modello scrive al primo tentativo.

Uso: python scripts/probe_generation.py q29 q12 q08 [--runs 2] [--model gemma4:e4b]
"""
import argparse
import os
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ids", nargs="+", help="id delle domande in eval/questions.yaml (es. q29)")
    parser.add_argument("--runs", type=int, default=1, help="quante volte ripetere la stessa richiesta")
    parser.add_argument("--model", default=None, help="modello Ollama (default: quello delle impostazioni)")
    parser.add_argument("--index-dir", type=Path, default=REPO_ROOT / "eval" / ".index")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "out" / "probe")
    args = parser.parse_args()

    index_dir = args.index_dir.resolve()
    os.environ["CHROMA_PERSIST_DIR"] = str(index_dir / "chroma")
    os.environ["SQLITE_DB_PATH"] = str(index_dir / "index.db")
    os.environ["IMAGES_DIR"] = str(index_dir / "images")

    import ollama

    from app.core.config import get_settings
    from app.core.generation.ollama_client import draft_json_schema
    from app.core.generation.prompt import build_prompt, source_ids
    from app.core.generation.rag_pipeline import retrieve_and_rank, select_generation_context

    settings = get_settings()
    model = args.model or settings.ollama_model
    questions = {q["id"]: q for q in yaml.safe_load((REPO_ROOT / "eval" / "questions.yaml").read_text(encoding="utf-8"))["domande"]}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    client = ollama.Client(host=settings.ollama_host, timeout=settings.ollama_timeout_seconds)

    for qid in args.ids:
        query = questions[qid]["domanda"]
        retrieval = retrieve_and_rank(query, settings)
        context = select_generation_context(retrieval, settings)
        chunks = [chunk for chunk, _ in context]
        prompt = build_prompt(query, chunks)
        (args.out_dir / f"{qid}_prompt.txt").write_text(prompt, encoding="utf-8")
        print(f"\n=== {qid}: {query}\ndecisione={retrieval.decision} modello={model} num_ctx={settings.ollama_num_ctx}")
        for source_id, (chunk, score) in zip(source_ids(len(chunks)), context):
            print(f"  {source_id} {score:.2f} {chunk.metadata.get('section_path')} ({len(chunk.text.split())} parole)")
        for run in range(args.runs):
            response = client.chat(
                model=model,
                messages=[{"role": "system", "content": prompt}, {"role": "user", "content": query}],
                format=draft_json_schema(source_ids(len(chunks))),
                options={"temperature": 0.1, "num_ctx": settings.ollama_num_ctx},
                think=settings.ollama_think,
            )
            print(
                f"--- run {run + 1}: prompt_tokens={response.get('prompt_eval_count')} "
                f"output_tokens={response.get('eval_count')} totale={response.get('total_duration', 0) / 1e9:.1f}s"
            )
            print(response["message"]["content"])


if __name__ == "__main__":
    main()
