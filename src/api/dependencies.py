"""
dependencies.py — FastAPI Dependency Injection
=================================================
Model servisi ve veritabanı session'ını endpoint'lere inject eder.
"""

from src.api.services.model_service import ModelService
from src.database.connection import get_db

# Global model service instance — lifespan'da yüklenir
model_service = ModelService()


def get_model_service() -> ModelService:
    """
    Model servisini döndürür.
    FastAPI dependency olarak kullanılır.
    """
    return model_service
