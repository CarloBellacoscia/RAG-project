"""Precaricamento all'avvio di embedder, reranker e modello generativo, e rinnovo periodico del `keep_alive`."""
import asyncio
import contextlib
import time

import structlog

logger = structlog.get_logger(__name__)


def preload_models() -> None:
    """Carica in memoria i modelli usati da retrieval/reranking/grounding."""
    from app.core.generation.grounding import get_embedder
    from app.core.ingestion.indexing import get_chroma_collection
    from app.core.retrieval.reranking import get_reranker

    start = time.perf_counter()
    get_chroma_collection()  # embedder denso (Chroma) + client persistente
    get_reranker()  # cross-encoder di reranking
    get_embedder()  # embedder per la similarità coseno del grounding
    logger.info("models_preloaded", elapsed_seconds=round(time.perf_counter() - start, 3))


def _load_llm() -> float:
    """Chiede a Ollama di caricare (o tenere) il modello con lo stesso `num_ctx` delle richieste: altrimenti lo ricarica."""
    import ollama

    from app.core.config import get_settings

    settings = get_settings()
    start = time.perf_counter()
    client = ollama.Client(host=settings.ollama_host, timeout=settings.ollama_timeout_seconds)
    client.generate(
        model=settings.ollama_model,
        prompt="",
        keep_alive=settings.ollama_keep_alive,
        options={"num_ctx": settings.ollama_num_ctx},
    )
    return time.perf_counter() - start


def preload_llm() -> None:
    """Carica il modello generativo all'avvio; se Ollama non risponde l'app parte comunque."""
    from app.core.config import get_settings

    settings = get_settings()
    try:
        elapsed = _load_llm()
    except Exception:
        logger.warning("llm_preload_failed", model=settings.ollama_model, exc_info=True)
        return
    logger.info("llm_preloaded", model=settings.ollama_model, elapsed_seconds=round(elapsed, 3))


async def keep_llm_warm(interval_seconds: float) -> None:
    """Rinnova il `keep_alive` del modello ogni `interval_seconds`; un errore si registra e il ciclo continua."""
    from app.core.config import get_settings

    model = get_settings().ollama_model
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            elapsed = await asyncio.to_thread(_load_llm)
        except Exception:
            logger.warning("llm_keepalive_failed", model=model, exc_info=True)
            continue
        logger.info("llm_keepalive", model=model, elapsed_seconds=round(elapsed, 3))


@contextlib.asynccontextmanager
async def llm_keepalive_task(interval_seconds: float):
    """Avvia `keep_llm_warm` in background per la durata del contesto (0 o meno: disattivato)."""
    if interval_seconds <= 0:
        yield
        return
    task = asyncio.create_task(keep_llm_warm(interval_seconds))
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
