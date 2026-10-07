# Assistente RAG per manuali di registratori di cassa

Assistente in italiano che risponde alle domande degli operatori di negozio leggendo il manuale PDF del registratore di
cassa (qui il manuale RCH PRINT! F, 73 pagine). Ogni risposta è un **piano operativo a passi**, con la **citazione della
pagina del manuale** per ogni blocco, le **immagini ritagliate** dal manuale e, quando non trova una risposta affidabile,
un **fallback strutturato** (domanda di chiarimento e sezioni correlate) invece di inventare.

Tutto gira **in locale**: nessun servizio cloud, nessun database da installare (FastAPI, ChromaDB embedded, BM25, SQLite,
Ollama). I requisiti funzionali sono in `docs/Challenge.pdf`.

**Cosa lo distingue**
- **Niente passi inventati.** Ogni tasto, numero, codice e messaggio del display scritto dal modello deve comparire nei
  frammenti del manuale che cita; un blocco che indica di fare ciò che il manuale vieta viene scartato.
- **Citazioni deterministiche.** Documento, pagina stampata e link li ricava il codice dal frammento citato, mai il modello.
- **Manuale letto per intero, anche i diagrammi.** Sequenze di tasti disegnate come diagrammi (letti con un modello di
  visione), display e scontrini d'esempio, figure con caselle e frecce.
- **Chiede invece di indovinare.** Per «storno», «annullo», «reso» (operazioni diverse con lo stesso nome) propone le
  opzioni da scegliere; sulle domande fuori ambito risponde con il fallback.
- **Misurabile.** Set di 93 domande annotate, metriche di retrieval e di esito, giudice LLM sul contenuto, log e tracing.

## Indice

1. [Requisiti](#requisiti)
2. [Installazione in locale](#installazione-in-locale)
3. [Installazione con Docker](#installazione-con-docker)
4. [Uso](#uso)
5. [Configurazione](#configurazione)
6. [Cosa è stato fatto](#cosa-è-stato-fatto)
7. [Risultati](#risultati)
8. [Struttura del progetto](#struttura-del-progetto)
9. [Limiti noti](#limiti-noti)
10. [Documentazione](#documentazione)

## Requisiti

| | Locale | Docker |
|---|---|---|
| Python | 3.11 o superiore (provato con 3.12) | nell'immagine |
| [Ollama](https://ollama.com) | installato e in esecuzione | nel compose |
| Modelli Ollama | `gemma4:e4b` (generazione, 3,2 GB in GPU), `qwen3-vl:4b` (solo ingestione) | scaricati dal compose |
| Memoria | 16 GB di RAM; GPU NVIDIA da 8 GB consigliata | idem, con NVIDIA Container Toolkit per la GPU |
| Disco | circa 15 GB (modelli Ollama, pesi Hugging Face, indici) | idem, nei volumi |

I tempi indicati sono misurati su Windows 11 con una RTX 3070 Ti da 8 GB. Senza GPU non è stato provato: la generazione
sarebbe molto più lenta.

## Installazione in locale

**1. Codice e dipendenze**

```bash
git clone <url-del-repository> && cd <cartella>
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Modelli Ollama** (con `ollama serve` in esecuzione)

```bash
ollama pull gemma4:e4b       # genera le risposte
ollama pull qwen3-vl:4b      # legge i diagrammi di tasti, solo durante l'ingestione
```

**3. Configurazione.** Copia `.env.example` in `.env`: contiene già `gemma4:e4b` come modello di generazione. Vedi
[Configurazione](#configurazione).

**4. Indicizza il manuale** (3-5 minuti, la lettura dei diagrammi usa `qwen3-vl:4b`)

```bash
python scripts/ingest.py             # salta se nulla è cambiato; --force reindicizza comunque
python scripts/check_index.py        # controllo di coerenza degli indici
```

Scrive ChromaDB (`app/data/chroma/`), l'indice BM25 (`app/data/bm25_index.pkl`), il database SQLite
(`app/data/audit.db`) e le immagini (`app/data/images/`).

**5. Avvia l'app**

```bash
uvicorn app.main:app
```

All'avvio carica embedder, reranker e il modello di generazione (circa un minuto). Poi: chat su
http://localhost:8000/, health check su `GET /api/health`.

**6. Test**

```bash
pytest                               # 312 test, circa 30 secondi, senza Ollama né indici
```

## Installazione con Docker

Servono Docker con Compose; per la GPU anche l'NVIDIA Container Toolkit (in WSL2 basta il driver di Windows).

```bash
docker compose up                                                   # CPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up   # GPU NVIDIA
```

Il compose avvia tre servizi: `ollama`, `ollama-pull` (scarica `gemma4:e4b` e `qwen3-vl:4b`, poi termina) e `api`.
Al **primo avvio** scarica i modelli, indicizza il manuale e precarica i modelli: alcuni minuti. Ai riavvii l'ingestione
salta se l'hash è invariato (`SKIP_INGEST=1` la esclude) e l'app risponde dopo circa 75 secondi; fino ad allora la porta
8000 rifiuta le connessioni. Poi: http://localhost:8000/.

- **Volumi:** `rag_data` (indici e immagini), `hf_cache` (pesi di embedder e reranker), `ollama_data`, `app_logs`.
- **Dopo una modifica al codice:** `docker compose up -d --build` (l'immagine contiene una copia di `app/` e `scripts/`).
  L'indice sopravvive; se cambia `_PIPELINE_VERSION` o `app/config/documents.yaml` l'ingestione riparte da sola.

| Cosa | Comando |
|---|---|
| In background / fermare | `docker compose up -d` / `docker compose stop` |
| Rimuovere container (indici conservati) / anche i volumi | `docker compose down` / `docker compose down -v` |
| Stato e log dell'app | `docker compose ps` · `docker compose logs -f api` |
| Log JSON dell'app | `docker compose exec api tail -n 50 logs/app.jsonl` |
| Modello caricato e uso della GPU | `docker compose exec ollama ollama ps` |

## Uso

**Chat.** Scrivi la domanda su http://localhost:8000/. Le pagine del manuale scelte compaiono subito, poi la risposta con:
- il piano a passi, ogni blocco con la sua citazione `[documento · p.N · «sezione»]`: un clic apre la pagina del manuale
  nel pannello a destra;
- le immagini ritagliate dal manuale (ingrandibili; «Vedi nella pagina» mostra la pagina con la figura evidenziata da un
  riquadro), le avvertenze di conformità e il livello di affidabilità;
- il pannello **«Perché questa risposta?»** con i frammenti recuperati, i loro punteggi e, in caso di fallback, il motivo.

**API.**

| Metodo e percorso | Scopo |
|---|---|
| `POST /api/query` | domanda (`question`, `model_filter` facoltativo) → risposta strutturata |
| `GET /api/documents` | manuali indicizzati e nomi accettati da `model_filter` |
| `GET /api/documents/{doc_id}` · `/pages/{page}` | il PDF · una pagina come PNG (`box=x0,y0,x1,y1` disegna un riquadro) |
| `GET /api/chunks/{chunk_id}` · `/api/images/{image_id}` | dettaglio di un chunk · immagine ritagliata |
| `GET /api/health` · `GET /api/metrics` | stato · metriche Prometheus |
| `POST /chat/stream` · `POST /chat` | risposta HTML in due fasi (SSE), usata dalla pagina · in un colpo |

```bash
curl -X POST http://localhost:8000/api/query -H "Content-Type: application/json" \
  -d '{"question": "come si cambia il rotolo di carta"}'
```

La risposta contiene `answer_text`, `steps` (introduzione, passi e chiusura, ciascuno con `instruction`, `citations`,
`images`), `citations` (documento, pagina stampata, sezione, `page_link`), `images`, `compliance_notes`,
`retrieved_chunks` con il punteggio di rerank, `confidence` e `confidence_level`, `timing` per fase e, se non risponde,
`fallback` (sezioni correlate, domanda di chiarimento, motivo). Risposta e fallback sono entrambi `200`.

## Configurazione

Tutti i valori hanno un default in `app/core/config.py`; `.env` (copia di `.env.example`) serve solo per gli scostamenti.

| Variabile | Default | Effetto |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:7b-instruct-q4_K_M` (nel `.env.example`: `gemma4:e4b`) | modello che genera le risposte; i risultati sotto sono con `gemma4:e4b` |
| `OLLAMA_VISION_MODEL` · `ENABLE_KEY_SEQUENCE_DETECTION` | `qwen3-vl:4b` · `true` | lettura dei diagrammi di tasti in ingestione |
| `RERANK_CONFIDENCE_THRESHOLD` | `0.3` | sotto questo punteggio, senza lookup esatti né parola rara nel titolo, scatta il fallback |
| `FALLBACK_RESCUE_THRESHOLD` | `0.6` | sopra, un «assente» del modello riceve un nuovo tentativo |
| `GENERATION_MAX_RETRIES` | `2` | nuovi tentativi dopo una risposta scartata dal controllo |
| `OLLAMA_KEEP_ALIVE` · `PRELOAD_LLM` · `LLM_KEEPALIVE_INTERVAL_SECONDS` | `30m` · `true` · `1200` | tengono il modello in memoria (il caricamento a freddo costa circa 7 s) |
| `LOG_FILE` | `./logs/app.jsonl` | log JSON con rotazione; vuoto = solo stdout |

## Cosa è stato fatto

```
PDF ─► INGESTION (una volta)                                   DOMANDA ─► QUERY (a ogni richiesta)
      parsing · colonne · OCR · boilerplate                         sinonimi · refusi (solo per BM25)
      sequenze di tasti · display · figure                          ricerca densa + BM25 ─► RRF ─► boost per tipo
      sezioni ─► chunk tipizzati ─► immagini                        lookup esatti: codice, messaggio, figura, glossario
      ChromaDB + BM25 + SQLite                                      reranking ─► soglia ─► chiarimento / fallback
                                                                    contesto ─► generazione ─► controllo deterministico
                                                                    risposta con citazioni, immagini, avvertenze
```

**Ingestione** (`app/core/ingestion/`)
- Testo e coordinate con pdfplumber, immagini e disegni con PyMuPDF; boilerplate (header e footer ricorrenti) tolto prima
  del chunking; numero di pagina **stampato** letto dal piè di pagina, perché le citazioni mostrano quello.
- **Testo a due colonne e pannelli:** display simulati, scontrini d'esempio e figure con caselle e frecce sono riconosciuti
  dal riquadro disegnato e dal font a larghezza fissa, tolti dal flusso e messi dopo il passo accanto, con la riga dello
  scontrino a cui punta ogni freccia. Gli scontrini e le viste del dispositivo sono allegati come ritagli, mai ricopiati.
- **Sequenze di tasti** («2 → 0 → 00 → REPARTO 5»): sono diagrammi che l'estrazione del testo legge in ordine sbagliato. Un
  modello di visione locale li legge; la lettura vale solo se le sue cifre coincidono con quelle del testo nativo.
- **Chunking strutturale**, mai a finestra fissa: una procedura per chunk (i passi non si spezzano), un chunk per codice
  errore e per voce di glossario. Ogni chunk ha `chunk_id`, `doc_id`, `doc_version`, tipo, pagine e avvertenze.
- **Indicizzazione:** ChromaDB (denso), BM25 e tabella SQLite per il match esatto dei codici errore. Il documento si
  sostituisce per intero e gli indici si riallineano; l'ingestione è idempotente (hash di PDF, versione della pipeline e
  configurazione del documento).

**Risposta** (`app/core/retrieval/`, `app/core/generation/`)
- **Retrieval ibrido** denso + sparso con Reciprocal Rank Fusion; la domanda non viene mai riscritta (sinonimi e refusi
  sono solo termini in più per la ricerca).
- **Lookup esatti** uniti ai risultati: codice errore, messaggio del display scritto in maiuscolo, casella di una figura
  («Spia POWER»), termine che il manuale definisce solo nel glossario («fiscalizzazione»).
- **Reranking** con cross-encoder e soglie. Poiché il punteggio non separa le domande con risposta da quelle fuori ambito,
  conta anche la parola rara della domanda nel titolo della sezione. Tra operazioni dallo stesso nome (storno, annullo,
  reso) si chiede quale serve.
- **Generazione** locale via Ollama con schema JSON forzato: un blocco per ogni azione, ciascuno con gli id dei frammenti
  da cui è tratto.
- **Controllo deterministico e bloccante:** tasti, codici, numeri e messaggi devono comparire nei frammenti citati, e nessun
  blocco può indicare ciò che un frammento vieta. Se la risposta non lo supera, nuovo tentativo con l'elenco dei problemi;
  alla fine, fallback.
- **Costruzione della risposta:** citazioni, immagini e livello di affidabilità vengono dai metadati e dai punteggi, non dal
  testo del modello. **Avvertenze:** le fisse (frasi copiate dal manuale e verificate all'ingestione, da `app/config/documents.yaml`) compaiono
  sempre per le sezioni citate; in più il modello scrive in un campo separato le condizioni dei frammenti che incidono sulla validità
  dell'operazione (chi può eseguirla, obblighi e divieti di legge, condizioni obbligatorie), controllate come i passi e
  citate con la loro pagina, senza ripetere le fisse.

**Interfaccia e API** (`app/frontend/`, `app/api/`): chat in HTML, Jinja2 e Alpine.js senza build, con invio in due fasi
(Server-Sent Events: prima le fonti, poi il testo validato), pagina del manuale con riquadro sulle figure, opzioni di
chiarimento cliccabili e API JSON con filtro per modello/versione del manuale (`model_filter`).

**Osservabilità** (`app/core/observability/`)
- Metriche Prometheus su `GET /api/metrics`: latenza per fase, chunk recuperati, immagini, esiti e motivo dei fallback.
- Log JSON (structlog), una riga per evento, correlati da `request_id`. **Tracing minimo:** ogni fase (`retrieval`,
  `rerank`, `generation`, più la richiesta intera) scrive un evento `span` con durata ed esito; una richiesta si segue con
  `jq 'select(.request_id=="…")' logs/app.jsonl`.
- Audit su SQLite: domanda, chunk consultati, versione del documento, confidenza ed esito.

**Valutazione** (`eval/`, `scripts/evaluate.py`, `scripts/judge.py`)
- Set di 93 domande annotate sul manuale (procedure, errori, glossario, sinonimi e refusi, fuori ambito, ambigue,
  figure), con la risposta attesa discorsiva di ogni domanda con risposta. Metriche di retrieval, esito, citazione e tempi.
- **Giudice LLM locale** (`qwen3.5:9b`) sul contenuto: due punteggi 0-2, fedeltà ai frammenti e fedeltà alla risposta attesa;
  la risposta è corretta se la somma è almeno 3. È un giudice automatico e può sbagliare: i punteggi bassi si rileggono a mano.
- Le definizioni delle metriche sono in `eval/README.md`.

## Risultati

Corsa del 05/10 sul set di 93 domande, `gemma4:e4b` su una RTX 3070 Ti da 8 GB (indice di valutazione, `evaluate.py`).

| Misura | Valore |
|---|---|
| Esito finale corretto (risposta, chiarimento o fallback come atteso) | **88/93** |
| Domande fuori ambito con fallback | 9/9 |
| Tempo di risposta (domande con risposta) | mediana 3,9 s, p95 8,5 s |
| Risposte corrette secondo il giudice LLM (grounding + risposta attesa ≥ 3 su 4) | **72/76** (95%); 72/81 (89%) contando le domande che dovevano rispondere e non l'hanno fatto |

Il percorso: sul primo set da 59 domande da 45 a 57 esiti corretti (indice senza visione → con visione, lookup esatti, nuovi
tentativi sul fallback); sulle 85 domande del set successivo da 76 a 81 (figure, scontrini, lookup per etichetta); sul set
da 93 domande 89/93 il 03/10 e 88/93 il 05/10, dove la differenza è una domanda intermittente. A indice invariato il modello
ha un rumore di circa una domanda: differenze di ±1 non sono significative. Il giudice LLM non è calibrato su etichette
umane: la percentuale è una stima.

## Struttura del progetto

```
app/
├── main.py                   # FastAPI: router, file statici, precaricamento dei modelli
├── api/routes/               # query, chunks, images, documents, health, metrics
├── config/documents.yaml     # per documento: avvisi del manuale, operazioni simili, nomi dei modelli
├── core/
│   ├── config.py             # impostazioni (pydantic-settings, .env)
│   ├── ingestion/            # parsing, OCR, sequenze di tasti, chunking, indicizzazione, pipeline
│   ├── retrieval/            # sinonimi e query, retrieval ibrido, reranking, chiarimento, filtro per manuale
│   ├── generation/           # prompt, schema, client Ollama, controllo deterministico, orchestratore
│   └── observability/        # log, tracing, metriche, audit, precaricamento
├── frontend/                 # pagina della chat, template Jinja2, stile
└── data/                     # manuale PDF; indici e immagini generati (mai committare)
docs/                         # Challenge.pdf, specifiche tecniche, stato dell'implementazione, prossimi passi
eval/                         # questions.yaml, risposte_attesa.yaml, risultati locali, README delle metriche
scripts/                      # ingest, check_index, evaluate, judge, probe_generation, script Docker
tests/                        # 312 test (non richiedono Ollama né indici)
Dockerfile · docker-compose.yml · docker-compose.gpu.yml · requirements.txt · requirements.lock
```

## Limiti noti

- **Un solo manuale.** Il filtro per modello/versione è provato solo con documenti sintetici. Il filtro «Digitare:» che
  riconosce i diagrammi di tasti è una convenzione di questo manuale.
- **Risposte ancora sbagliate o incomplete:** «non taglia lo scontrino» risponde sull'errore E40 invece di E65; il modello
  X 3000 (assente dal manuale) non viene segnalato; il reso di un solo articolo spiega la nota di credito; alcune procedure
  lunghe omettono passi. La domanda sull'errore E80 va a volte in fallback perché il modello scrive male il messaggio e il
  controllo lo scarta.
- **Tempo di risposta** dipende dalla lunghezza del testo (circa 105 token/s): le procedure lunghe superano gli 8 s.
- **Livello di affidabilità:** misura la pertinenza della fonte, non la correttezza del testo.
- **Immagini:** diagrammi vettoriali senza griglia ed evidenziazioni (il cerchio giallo del DGFE) non si estraggono.
- **Alpine.js** si carica da una CDN: senza rete i pulsanti a comparsa non funzionano. **OCR** mai provato su un manuale
  scannerizzato di prova.

## Documentazione

- `docs/STATO_IMPLEMENTAZIONE.md`: cosa fa il codice e perché, con le misure e i problemi aperti.
- `docs/NEXT_STEPS.md`: lavoro rimasto e come riprendere.
- `eval/README.md`: metriche, giudice LLM e come lanciare le valutazioni.
- `docs/Challenge.pdf` e `docs/specs/`: requisiti e specifiche tecniche.
