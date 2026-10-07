"""Router per l'esposizione delle metriche Prometheus (`GET /api/metrics`)."""
from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

router = APIRouter(tags=["metrics"])


@router.get("/metrics")
def get_metrics() -> Response:
    """Espone le metriche di retrieval/generazione in formato Prometheus."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
