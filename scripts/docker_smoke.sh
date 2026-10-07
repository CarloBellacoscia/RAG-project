#!/bin/sh
# Prova end-to-end dello stack Docker: avvio, ingestione, risposte, riavvio.
#
# Uso (da WSL, nella cartella del repo):
#   scripts/docker_smoke.sh            # CPU
#   scripts/docker_smoke.sh gpu        # con docker-compose.gpu.yml
#   KEEP=1 scripts/docker_smoke.sh     # non spegne lo stack alla fine
#
# Parte da volumi vuoti solo se si lancia prima `docker compose down -v`. Il primo avvio scarica i
# modelli (alcuni GB) e indicizza con la visione: può richiedere 10-20 minuti (TIMEOUT, in secondi).
set -u

BASE_URL="${BASE_URL:-http://localhost:8000}"
TIMEOUT="${TIMEOUT:-1800}"
FILES="-f docker-compose.yml"
[ "${1:-}" = "gpu" ] && FILES="$FILES -f docker-compose.gpu.yml"
DC="docker compose $FILES"

PASS=0
FAIL=0
ok()   { PASS=$((PASS + 1)); echo "  OK   $1"; }
ko()   { FAIL=$((FAIL + 1)); echo "  FAIL $1"; }
check() { # check "descrizione" comando...
    desc="$1"; shift
    if "$@" >/dev/null 2>&1; then ok "$desc"; else ko "$desc"; fi
}
now() { date +%s; }

wait_healthy() { # attende /api/health entro TIMEOUT secondi, stampa i secondi impiegati
    start=$(now)
    while ! curl -fsS "$BASE_URL/api/health" >/dev/null 2>&1; do
        if [ $(( $(now) - start )) -ge "$TIMEOUT" ]; then echo "timeout"; return 1; fi
        sleep 5
    done
    echo $(( $(now) - start ))
}

ask() { # ask "domanda" -> corpo JSON
    curl -fsS -X POST "$BASE_URL/api/query" -H 'Content-Type: application/json' \
        -d "{\"question\": \"$1\"}"
}

echo "== 1. Build"
$DC build || { echo "build fallita"; exit 1; }
docker image ls --format '   immagine {{.Repository}}:{{.Tag}} {{.Size}}' | grep -i "$(basename "$PWD")" || true

echo "== 2. Primo avvio (modelli, ingestione, precaricamento)"
$DC up -d || { echo "up fallito"; exit 1; }
secs=$(wait_healthy) && ok "api healthy dopo ${secs} s" || { ko "api non healthy entro ${TIMEOUT} s"; $DC logs --tail 60 api; exit 1; }
models=$($DC exec -T ollama ollama list | awk 'NR>1 {print $1}' | sort | tr '\n' ' ')
echo "   modelli Ollama presenti: $models"
check "solo i due modelli previsti" sh -c "[ \$(echo $models | wc -w) -eq 2 ]"
check "check_index coerente" $DC exec -T api python scripts/check_index.py
check "log: modelli precaricati" sh -c "$DC logs api | grep -q models_preloaded"
check "log: LLM precaricato" sh -c "$DC logs api | grep -q llm_preloaded"

echo "== 3. Funzionale"
check "GET / -> 200" curl -fsS -o /dev/null "$BASE_URL/"
r=$(ask "Come si cambia il rotolo della carta?")
echo "$r" | grep -q '"fallback":null' && ok "q01 risponde (nessun fallback)" || ko "q01 in fallback o errore"
echo "$r" | grep -q '"citations"' && ok "q01 ha citazioni" || ko "q01 senza citazioni"
r=$(ask "Come collego il POS alla cassa?")
echo "$r" | grep -q '"fallback":{' && ok "q53 (fuori ambito) in fallback" || ko "q53 non in fallback"
check "pagina 14 come PNG" sh -c "curl -fsS '$BASE_URL/api/documents/printf/pages/14' | head -c 8 | grep -q PNG"
check "pagina 9999 -> 404" sh -c "[ \$(curl -s -o /dev/null -w '%{http_code}' '$BASE_URL/api/documents/printf/pages/9999') = 404 ]"

echo "== 4. Riavvio senza azzerare i volumi (ingestione saltata)"
$DC down
start=$(now)
$DC up -d
secs=$(wait_healthy) && ok "ripartita dopo ${secs} s (indice conservato)" || ko "riavvio non riuscito"
check "ingestione saltata (hash invariato)" sh -c "$DC logs api | grep -q 'Indice già aggiornato'"
check "q01 risponde ancora" sh -c "ask() { curl -fsS -X POST '$BASE_URL/api/query' -H 'Content-Type: application/json' -d '{\"question\": \"Come si cambia il rotolo della carta?\"}'; }; ask | grep -q '\"fallback\":null'"

echo "== 5. Suite di test nel container"
check "pytest" $DC run --rm --no-deps -v "$PWD/tests:/app/tests:ro" -v "$PWD/eval:/app/eval:ro" --entrypoint python api -m pytest -q /app/tests

echo
echo "Risultato: $PASS ok, $FAIL falliti"
[ "${KEEP:-0}" = "1" ] || $DC down
[ "$FAIL" -eq 0 ]
