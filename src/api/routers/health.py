"""
health.py — GET /health ve GET /stats Endpoint'leri
======================================================
API ve model sağlık kontrolü, tahmin istatistikleri.
"""

import logging
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from src.database.connection import get_db, check_connection
from src.api.dependencies import get_model_service
from src.api.services.model_service import ModelService
from src.api.services.db_service import get_stats
from src.api.schemas.prediction import HealthResponse, StatsResponse

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Sağlık kontrolü",
    description="API, model ve veritabanı durumunu kontrol eder.",
    tags=["Health"],
)
async def health_check(
    model_svc: ModelService = Depends(get_model_service),
):
    """API sağlık kontrolü endpoint'i."""
    db_connected = check_connection()

    return HealthResponse(
        status="healthy" if model_svc.is_loaded and db_connected else "degraded",
        model_loaded=model_svc.is_loaded,
        model_version=model_svc.model_version if model_svc.is_loaded else None,
        database_connected=db_connected,
    )


@router.get(
    "/stats",
    response_model=StatsResponse,
    summary="Tahmin istatistikleri",
    description="Son N dakikanın tahmin istatistiklerini döndürür.",
    tags=["Stats"],
)
async def get_prediction_stats(
    minutes: int = Query(
        default=60,
        ge=1,
        le=1440,
        description="İstatistik zaman penceresi (dakika)",
    ),
    db: Session = Depends(get_db),
):
    """Son N dakikanın istatistiklerini döndürür."""
    stats = get_stats(db, minutes=minutes)
    return StatsResponse(**stats)
