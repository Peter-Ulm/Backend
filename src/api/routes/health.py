
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter
from pydantic import BaseModel

from src.core.config import settings

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str
    llm_provider: str
    collection: str
    uptime_seconds: float


import time as _time
_BOOT_TS = _time.monotonic()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description=(
        "Liveness probe. Returns 200 with server status and process uptime. "
        "Must respond in under 100ms at all times."
    ),
)
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version="1.0.0",
        timestamp=datetime.now(timezone.utc).isoformat(),
        llm_provider=settings.LLM_PROVIDER,
        collection=settings.CHROMA_COLLECTION_NAME,
        uptime_seconds=round(_time.monotonic() - _BOOT_TS, 3),
    )