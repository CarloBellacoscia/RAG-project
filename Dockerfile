FROM python:3.12-slim

# Tesseract (+ italiano) e poppler per l'OCR delle pagine scansionate; curl per gli healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-ita \
    poppler-utils \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch solo CPU (embedder e reranker sono modelli piccoli): evita ~2 GB di librerie CUDA.
# La versione è quella del lock, con la build CPU.
RUN pip install --no-cache-dir torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu

# Dipendenze bloccate (requirements.lock = pip freeze dell'ambiente testato, senza torch)
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock

COPY app/ app/
COPY scripts/ scripts/

# Utente non root; i pesi Hugging Face vanno su un volume (HF_HOME), i dati generati in app/data.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /models/hf /app/logs \
    && chown -R app:app /app /models \
    && chmod +x scripts/docker-entrypoint.sh
USER app

ENV HF_HOME=/models/hf \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1

EXPOSE 8000

# Il lifespan precarica modelli e LLM prima di accettare richieste: health verde = app pronta.
HEALTHCHECK --interval=15s --timeout=5s --start-period=600s --retries=5 \
    CMD curl -fsS http://localhost:8000/api/health || exit 1

ENTRYPOINT ["scripts/docker-entrypoint.sh"]
