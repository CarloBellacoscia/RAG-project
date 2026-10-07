"""Entrypoint dell'applicazione FastAPI."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import chunks, documents, health, images, metrics, query
from app.core.observability.logging import configure_logging
from app.core.config import get_settings
from app.core.observability.warmup import llm_keepalive_task, preload_llm, preload_models
from app.frontend.routes import STATIC_DIR
from app.frontend.routes import router as frontend_router

configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Precarica i modelli (embedder, reranker, LLM in Ollama) all'avvio e tiene caldo l'LLM."""
    settings = get_settings()
    preload_models()
    if settings.preload_llm:
        preload_llm()
    async with llm_keepalive_task(settings.llm_keepalive_interval_seconds if settings.preload_llm else 0):
        yield


app = FastAPI(title="RAG multimodale — manuali registratore di cassa", lifespan=lifespan)

app.include_router(health.router, prefix="/api")
app.include_router(metrics.router, prefix="/api")
app.include_router(query.router, prefix="/api")
app.include_router(chunks.router, prefix="/api")
app.include_router(images.router, prefix="/api")
app.include_router(documents.router, prefix="/api")

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(frontend_router)
