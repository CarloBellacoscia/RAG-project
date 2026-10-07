"""Configurazione applicativa letta da variabili d'ambiente / .env."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Impostazioni dell'ingestion e dell'app (sovrascrivibili da .env)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Storage
    chroma_persist_dir: str = "./app/data/chroma"
    sqlite_db_path: str = "./app/data/audit.db"
    images_dir: str = "./app/data/images"
    hf_home: str | None = None
    documents_manifest_path: str = "./app/config/documents.yaml"

    # Log JSON: sempre su stdout, anche su file (con rotazione) se `log_file` non è vuoto
    log_file: str = "./logs/app.jsonl"
    log_max_bytes: int = 5_000_000
    log_backup_count: int = 5

    # Modelli
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # OCR (disattivato: le pagine scannerizzate restano senza testo e marcate `ocr_low_confidence`)
    ocr_enabled: bool = True
    ocr_lang: str = "ita"
    ocr_confidence_threshold: float = 60.0
    tesseract_cmd: str | None = None
    poppler_path: str | None = None

    # Parsing / boilerplate
    scanned_page_density_threshold: float = 0.15
    boilerplate_top_n_lines: int = 3
    boilerplate_min_page_ratio: float = 0.8

    # Chunking
    chunk_max_tokens_general: int = 500
    chunk_max_tokens_procedure: int = 1200

    # Immagini più piccole di così (strisce di pochi punti) non si estraggono
    min_image_dimension_pt: float = 3.0

    # Sequenze di tasti lette dal modello di visione (solo in ingestion)
    enable_key_sequence_detection: bool = True
    ollama_vision_model: str = "qwen3-vl:4b"
    key_sequence_vl_num_ctx: int = 4096  # il default di qwen3-vl (256K) non entra in una GPU da 8 GB
    key_sequence_lexical_match_threshold: float = 0.8  # quota di cifre lette che deve esistere nel testo nativo

    # Retrieval
    dense_top_k: int = 30
    sparse_top_k: int = 30
    rrf_k: int = 60
    hybrid_top_n: int = 20
    disambiguation_margin: float = 0.15
    type_boost_factor: float = 1.2

    # Reranking
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    rerank_top_k: int = 3
    rerank_confidence_threshold: float = 0.3  # sotto, fallback (salvo lookup esatti o parola rara nel titolo)
    # Un chunk entra nel contesto se supera il pavimento assoluto e la frazione del punteggio migliore
    chunk_confidence_margin: float = 0.5
    chunk_confidence_floor: float = 0.2
    # Livello di affidabilità mostrato, dal punteggio di rerank del miglior frammento citato
    confidence_high_threshold: float = 0.9
    confidence_medium_threshold: float = 0.5

    # Generazione (Ollama locale)
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct-q4_K_M"
    generation_max_retries: int = 2
    fallback_rescue_threshold: float = 0.6  # da qui un "assente" del modello si contesta una volta
    title_match_max_titles: int = 4  # parola "rara" = nei titoli di al più tante sezioni
    label_match_max_labels: int = 1  # parola "rara" = in al più tante caselle di figura
    title_match_min_score: float = 0.05
    ollama_timeout_seconds: float = 60.0
    ollama_num_ctx: int = 8192  # contesto esplicito: alcuni default (262K) non entrano in VRAM
    ollama_think: bool = False
    ollama_keep_alive: str = "30m"
    preload_llm: bool = True
    llm_keepalive_interval_seconds: int = 1200  # 0 = nessun rinnovo; deve stare sotto `ollama_keep_alive`

    # Grounding
    grounding_min_similarity: float = 0.5


@lru_cache
def get_settings() -> Settings:
    """Istanza condivisa delle impostazioni."""
    return Settings()
