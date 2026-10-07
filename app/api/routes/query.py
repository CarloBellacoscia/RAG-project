"""Route `POST /api/query`: domanda in JSON, piano operativo con citazioni (o fallback) in risposta.

Successo e fallback rispondono 200; un errore interno (es. Ollama irraggiungibile) risponde 503.
"""
import uuid

import structlog
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.core.generation.rag_pipeline import answer_query
from app.core.generation.schema import RagAnswer
from app.core.observability.audit import audit_answer
from app.core.observability.request_log import log_answered
from app.core.observability.tracing import trace

router = APIRouter(prefix="/query", tags=["query"])
logger = structlog.get_logger(__name__)


class QueryRequest(BaseModel):
    """Richiesta utente al sistema RAG."""

    question: str
    model_filter: str | None = None  # modello/manuale ("PRINT! F"): filtro morbido, vedi `retrieval.document_scope`


@router.post("", response_model=RagAnswer)
def post_query(request: QueryRequest) -> RagAnswer:
    """Risponde a una domanda; i tempi per fase sono in `timing` e nel log."""
    request_id = str(uuid.uuid4())
    log = logger.bind(request_id=request_id)
    log.info("query_received", question=request.question, model_filter=request.model_filter)

    try:
        with trace(request_id, "query", route="/api/query"):
            answer = answer_query(request.question, model_filter=request.model_filter)
    except Exception:
        log.exception("query_failed")
        raise HTTPException(status_code=503, detail="Servizio di generazione temporaneamente non disponibile")

    log_answered(log, "query_answered", answer)
    audit_answer(request_id, request.question, answer, source="api")
    return answer
