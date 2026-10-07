"""Metriche Prometheus della pipeline RAG.

TTFT = dalla richiesta a Ollama al primo token; hit@k = il miglior candidato dopo il rerank supera
`rerank_confidence_threshold` (qualità del retrieval, indipendente dall'esito della generazione).
"""
from prometheus_client import Counter, Histogram

# Latenza per fase (secondi)
RETRIEVAL_LATENCY = Histogram("rag_retrieval_latency_seconds", "Tempo di retrieval ibrido (denso+sparso+RRF+boost)")
RERANK_LATENCY = Histogram("rag_rerank_latency_seconds", "Tempo di reranking con cross-encoder")
GENERATION_TTFT_LATENCY = Histogram(
    "rag_generation_ttft_seconds", "Time to first token: tempo dalla richiesta a Ollama al primo chunk ricevuto"
)
GENERATION_LATENCY = Histogram(
    "rag_generation_latency_seconds", "Tempo totale di generazione via Ollama (TTFT + decodifica)"
)
E2E_LATENCY = Histogram("rag_e2e_latency_seconds", "Tempo totale end-to-end di answer_query() (intera pipeline)")

# Volumi
CHUNKS_RETRIEVED = Histogram(
    "rag_chunks_retrieved_count",
    "Numero di chunk recuperati dal retrieval ibrido (prima del reranking)",
    buckets=(0, 1, 5, 10, 15, 20, 25, 30),
)
IMAGES_ATTACHED = Histogram(
    "rag_images_attached_count",
    "Numero di immagini allegate alla risposta finale",
    buckets=(0, 1, 2, 3, 5, 10),
)

# Contatori per tassi (rate calcolato lato consumer, es. Grafana/PromQL)
QUERIES_TOTAL = Counter("rag_queries_total", "Totale query ricevute da answer_query()")
HIT_AT_K_TOTAL = Counter("rag_hit_at_k_total", "Query per esito hit@k", ["hit"])
FALLBACK_TOTAL = Counter("rag_fallback_total", "Query risposte con fallback invece di una risposta", ["reason"])
GENERATION_REJECTED_TOTAL = Counter(
    "rag_generation_rejected_total",
    "Risposte del modello scartate e rigenerate (schema non valido, forma, elementi non presenti nelle fonti)",
    ["reason"],
)
