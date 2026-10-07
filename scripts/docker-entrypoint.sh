#!/bin/sh
# Avvio del container api: attende Ollama, indicizza il manuale se serve, poi lancia l'app.
#
# L'ingestione è idempotente: se l'hash (PDF + versione della pipeline + documents.yaml) non è
# cambiato, `scripts/ingest.py` risponde "Indice già aggiornato" e non tocca nulla. Si salta con
# SKIP_INGEST=1. Il primo avvio con la visione (sequenze di tasti) impiega 3-5 minuti.
set -eu

OLLAMA_URL="${OLLAMA_HOST:-http://localhost:11434}"
WAIT_SECONDS="${OLLAMA_WAIT_SECONDS:-180}"

echo "[entrypoint] attendo Ollama su ${OLLAMA_URL} (massimo ${WAIT_SECONDS} s)"
elapsed=0
until curl -fsS "${OLLAMA_URL}/api/tags" >/dev/null 2>&1; do
    if [ "$elapsed" -ge "$WAIT_SECONDS" ]; then
        echo "[entrypoint] Ollama non risponde dopo ${WAIT_SECONDS} s: esco" >&2
        exit 1
    fi
    sleep 2
    elapsed=$((elapsed + 2))
done
echo "[entrypoint] Ollama raggiungibile dopo ${elapsed} s"

if [ "${SKIP_INGEST:-0}" = "1" ]; then
    echo "[entrypoint] SKIP_INGEST=1: ingestione saltata"
else
    echo "[entrypoint] ingestione del manuale (salta se l'hash è invariato)"
    python scripts/ingest.py
fi

echo "[entrypoint] avvio dell'app"
exec uvicorn app.main:app --host 0.0.0.0 --port 8000
