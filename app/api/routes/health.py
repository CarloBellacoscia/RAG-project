"""Router di health check."""
from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
def get_health() -> dict[str, str]:
    """Ritorna lo stato di salute del servizio."""
    return {"status": "ok"}
