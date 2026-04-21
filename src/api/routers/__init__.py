"""
Fraud Detection — API Routers Package
"""

from src.api.routers.predict import router as predict_router
from src.api.routers.health import router as health_router

__all__ = ["predict_router", "health_router"]
