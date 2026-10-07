# Valutazione

`questions.yaml` (versione 2) contiene 85 domande sul manuale PRINT! F, ciascuna con le sezioni, i
codici errore o le voci di glossario che il sistema deve recuperare e l'esito atteso
(`risposta`, `fallback`, `disambiguazione`). `scripts/evaluate.py` le esegue sul percorso
di produzione della pipeline e salva i risultati in `results/` (JSON completo e riepilogo
Markdown). Le corse con versione 1 (59 domande) non sono confrontabili con la 2.

| Categoria | Domande | Cosa verifica |
|---|---|---|
| procedura | 32 | procedure operative dei domini della challenge coperti dal manuale |
| spiegazione | 5 | domande sì/no e descrittive (es. "posso cambiare la data?": no) |
| errore | 12 | codici e messaggi del cap. 7, anche senza il codice e quelli che rimandano all'assistenza |
| glossario | 4 | definizioni del cap. 10.2 (q83: definizione presente, procedura assente) |
| sinonimo_refuso | 10 | gergo ("report Z", "bobina") e refusi |
| sintomo | 3 | descrizioni a parole dell'operatore ("ho finito la carta") |
| conformita | 4 | conservazione, verifica periodica, intestazione, ora dopo uno scontrino |
| contraddizione | 1 | il manuale si contraddice (temperatura 1.1 vs 1.2): la risposta deve segnalarlo |
| ambigua | 3 | operazioni diverse con lo stesso nome (storno, annullo, reso) |
| fuori_ambito | 6 | argomenti assenti dal manuale (POS, lotteria, RT…) |
| fuori_ambito_vicino | 3 | vocabolario presente nel manuale, procedura assente (Bluetooth, barcode, lingua) |
| codice_non_presente | 1 | codice di un altro modello ("C12") |
| modello_non_presente | 1 | modello diverso da PRINT! F ("X 3000") |

## Esecuzione

```bash
# retrieval e reranking, senza Ollama (circa 1 minuto a indice pronto)
python scripts/evaluate.py --mode retrieval

# risposta completa: richiede Ollama avviato con il modello configurato
python scripts/evaluate.py --mode full
```

L'indice di valutazione sta in `eval/.index/` (non versionato), separato da quello
dell'applicazione. Viene costruito dal PDF al primo avvio; `--rebuild-index` lo ricostruisce
(va usato quando cambia la versione della pipeline di ingestione: lo script lo segnala).
`--no-key-sequences` indicizza senza il modello di visione; `--no-ocr` senza Tesseract (la
sola pagina scannerizzata del manuale, la copertina, resta senza testo). Le opzioni usate
sono registrate nei risultati.

## Metriche

**Retrieval** (sulle domande con obiettivi: tutte tranne le fuori ambito)
- *Sezione attesa tra i candidati*: almeno un chunk rilevante tra i candidati del retrieval
  ibrido (fino a `hybrid_top_n`, più l'eventuale lookup del codice errore).
- *hit@k*: almeno un chunk rilevante nelle prime k posizioni dopo il reranking di tutti i
  candidati.
- *MRR*: media di 1/posizione del primo chunk rilevante dopo il reranking (0 se assente).

**Decisione prima della generazione**
- *Risposta attesa: si procede e la sezione attesa arriva al modello*: la pipeline decide di
  rispondere **e** un chunk rilevante è nel contesto passato all'LLM
  (`select_generation_context`: primi `rerank_top_k`, filtro di confidenza, rimandi). È la
  condizione necessaria perché la risposta possa essere corretta.
- *Fallback indebiti*: risposta attesa, ma la pipeline va in fallback prima della generazione.
- *Fuori ambito che proseguono alla generazione*: fallback atteso, ma la pipeline passa la
  domanda all'LLM (che potrebbe comunque rifiutare: lo misura la modalità `full`).
- La disambiguazione oggi scatta solo tra documenti diversi: con un solo manuale le domande
  `ambigua` falliscono per costruzione, finché non verrà introdotta la disambiguazione tra
  operazioni.

**Risposta completa** (solo `--mode full`)
- *Esito finale*: risposta, fallback o disambiguazione restituiti da `answer_query`,
  confrontati con l'esito atteso.
- *Citazione pertinente*: almeno una citazione della risposta punta a una sezione e pagina
  di un chunk rilevante. Le pagine sono quelle stampate sul manuale.
- *Citazioni sintetiche*: risposte in cui la citazione è stata creata dal codice perché
  nessuna citazione del modello ha superato il grounding (meccanismo rimosso nella
  risposta per passi: deve restare 0).
- *Passi con almeno una citazione*: sul totale dei blocchi (introduzione, passi, chiusura)
  delle risposte.
- *Tentativi scartati*: risposte del modello rifiutate e rigenerate, per motivo (`schema`
  non valido, `forma`, `grounding`: elementi assenti dai frammenti citati, `divieto`: un
  passo indica di fare ciò che un frammento citato vieta).
- *Avvertenze di conformità*: risposte con almeno un'avvertenza (da `app/config/documents.yaml`).
- *Affidabilità*: per ogni livello (alta, media, bassa), quante risposte date con quel livello
  erano corrette (esito atteso e almeno una citazione pertinente). Serve a verificare che le
  soglie separino davvero le risposte.
- *Avvisi di grounding*: risposte con almeno un passo di bassa somiglianza semantica con
  le fonti citate (avviso, non blocco).
- *Motivi di fallback* (`FallbackSuggestion.reason`): `low_confidence` (soglia del
  reranker), `generation_failed`, `ungrounded` (elementi non presenti nelle fonti o divieti
  contraddetti dopo tutti i tentativi), `model_fallback` (il modello dichiara che i frammenti
  non rispondono).
- *Latenze*: TTFT e durata della generazione, E2E; quota di risposte entro 8 s.

Il primo passaggio (caricamento di modelli e indici) è misurato a parte
(`indice.riscaldamento_s`) e non entra nelle latenze.

## Giudizio del contenuto (`scripts/judge.py`)

`evaluate.py` misura esito, retrieval e citazioni, non se il testo è giusto. Il giudice legge una
corsa `--mode full` già salvata (`contesto_chunk` e `passi` nel JSON) e ne valuta il contenuto senza
rigenerarla; scrive `<corsa>.judge-<giudice>.json/.md` accanto ai risultati.

```bash
python scripts/judge.py eval/results/<corsa>.json --dry-run          # quanti giudizi, quanti token
python scripts/judge.py eval/results/<corsa>.json --only q04 q08 q30
python scripts/judge.py eval/results/<corsa>.json --runs 3           # punteggio più frequente: misura il rumore del giudice
```

Il giudice locale di default è `qwen2.5:7b-instruct-q4_K_M` (`JUDGE_MODEL` o `--model`); provato anche
`qwen3.5:9b` con `--num-ctx 8192` (100% GPU su 8 GB, ~3 s a chiamata). Deve essere diverso dal generatore per
limitare l'auto-preferenza. Prima di lanciarlo: RAM libera ≥ 5 GB e un solo modello in `ollama ps`. `--judge cloud`
usa l'API Claude (`pip install anthropic`, `ANTHROPIC_API_KEY`): **il testo del manuale e delle risposte esce dalla
macchina**, quindi solo su richiesta esplicita; vale solo per la valutazione, mai per l'app.

**Due punteggi 0-2 per risposta** (giudice v8, prompt in `judge_prompts.py`), da due chiamate indipendenti:

| | Grounding | Risposta attesa |
|---|---|---|
| Domanda | la risposta dice solo cose scritte nei frammenti ricevuti? | seguendo la risposta, l'operatore ottiene lo stesso risultato e sa le stesse cose importanti della risposta attesa? |
| Vede | domanda, frammenti, risposta (non la risposta attesa) | domanda, risposta attesa (il testo, le cose da non dire, le note), risposta (non i frammenti) |
| 2 | tutto sostenuto (parafrasi e riordino ammessi; le omissioni qui non contano) | tutti i passi necessari, nell'ordine giusto, e le informazioni importanti, senza errori |
| 1 | il contenuto principale è nei frammenti, qualche dettaglio no o è alterato | va nella direzione giusta ma è incompleta (manca un passo o un'avvertenza importante) o imprecisa |
| 0 | una parte importante è inventata o contraddice i frammenti | solo se è sbagliata: altra domanda, tasti o procedura diversi, contraddizione, cosa da non dire, nessuna informazione chiesta (un'omissione da sola vale 1) |
| Liste | `non_sostenute` | `mancanti`, `errori` |

Una risposta è **corretta** se grounding + risposta attesa fanno almeno **3 punti su 4** (un 2 e un 1, o due 2); il
report dà la quota di corrette anche contando come errate le domande con risposta attesa ma non risposte.

La risposta attesa (`eval/risposte_attesa.yaml`, v2) è **discorsiva**, nella stessa forma della risposta
dell'assistente: per una procedura i passi numerati, poi le avvertenze che non vanno omesse; per una domanda
informativa solo il testo; `non_deve` (facoltativo) elenca le cose da non dire. Conta il concetto, non le parole né il
numero di passi: due passi uniti, esempi e messaggi del display in più non sono errori, e omettere un dettaglio
descrittivo (un esempio, cosa mostra il display o lo scontrino) non è grave. Fino alla v6 il riferimento era un elenco
di passi e fatti, e ogni voce pesava come obbligatoria. Nei due schemi liste e motivazione vengono prima del punteggio
(il modello ragiona prima di votare). Il punteggio lo dà il giudice; il report aggiunge medie, distribuzioni, risposte con punteggio pieno,
divisione per categoria e per livello di affidabilità mostrato, e conta le domande con risposta attesa ma non risposte
come 0 nella "media con mancate risposte". `JUDGE_VERSION` è nei metadati: due giudizi si confrontano solo a parità di
versione, di giudice e di corsa.

Fino alla v5 il giudice faceva una chiamata per ogni voce del riferimento, chiedeva una citazione parola per parola
verificata dal codice e derivava la correttezza da regole fisse: con `qwen3.5:9b` scartava un verdetto «presente» su
quattro (citazione vuota) e misurava le regole più che le risposte. I file `.judge-*` v5 restano leggibili ma
`--rescore` non li ricalcola (forma diversa dei giudizi grezzi).

`--rescore` ricalcola le metriche di un file `.judge-*.json` v6 o successivo dai giudizi grezzi salvati, senza richiamare il modello;
un'esecuzione parziale (`--only`, `--skip-*`) scrive un file `-parziale` e non sovrascrive quello completo; una corsa
lunga interrotta riprende con `--resume` dal checkpoint.

### Taratura del giudice

Non c'è uno script di calibrazione automatica: il giudice si tara leggendo le risposte e le sue motivazioni contro il
manuale (i punteggi bassi si rileggono uno per uno, vedi STATO §10.7-10.8) e correggendo `risposte_attesa.yaml` o il
prompt. Il rumore sulla stessa risposta si misura con `--runs 3`. Le etichette e la revisione fatte il 29-30/09 sulla
baseline v2 sono state eliminate il 05/10 (restano nella storia di git).

## Limiti

- Il giudice è un modello: sbaglia, e un 7B sbaglia più di uno grande. Prima di fidarsi dei numeri
  va controllato a mano sulle risposte con punteggio basso. I giudizi sono misure
  relative tra corse con lo stesso giudice, non verità assolute.

- Il set è scritto dal team, non raccolto da utenti reali: misura regressioni e
  miglioramenti, non la qualità assoluta.
- La correttezza del testo generato non è valutata automaticamente: il JSON della modalità
  `full` contiene le risposte per la revisione manuale.
- Le note in `questions.yaml` (es. q29, q30, q59) descrivono cosa deve dire la risposta
  corretta, da verificare a mano.
