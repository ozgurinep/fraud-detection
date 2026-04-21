"""
main.py — FastAPI Uygulama Tanımı
====================================
Fraud Detection API ana giriş noktası.
Lifespan ile model yükleme, router bağlama ve CORS yapılandırması.

Çalıştırma:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import logging
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers.predict import router as predict_router
from src.api.routers.health import router as health_router
from src.api.dependencies import model_service
from src.database.connection import create_tables

load_dotenv()

# Logging yapılandırması
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================
# Lifespan — Uygulama başlatma ve kapatma
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan event handler.
    - Startup: Model yükleme, DB tablo oluşturma
    - Shutdown: Temizlik
    """
    # ── Startup ──────────────────────────────────────
    logger.info("🚀 Fraud Detection API başlatılıyor...")

    # Veritabanı tablolarını oluştur (yoksa)
    try:
        create_tables()
        logger.info("✅ Veritabanı tabloları hazır")
    except Exception as e:
        logger.warning(f"⚠️  DB tabloları oluşturulamadı (DB bağlı değil olabilir): {e}")

    # Model yükle
    try:
        model_service.load()
        logger.info(f"✅ Model yüklendi: {model_service.model_version}")
    except FileNotFoundError as e:
        logger.warning(f"⚠️  Model yüklenemedi: {e}")
        logger.warning("   API 'degraded' modda çalışacak — /predict 503 döndürecek")
    except Exception as e:
        logger.error(f"❌ Model yükleme hatası: {e}", exc_info=True)

    logger.info("🟢 API hazır")
    yield

    # ── Shutdown ─────────────────────────────────────
    logger.info("🔴 Fraud Detection API kapatılıyor...")


# ============================================================
# FastAPI Uygulama
# ============================================================

app = FastAPI(
    title="Fraud Detection API",
    description=(
        "AI-powered gerçek zamanlı kredi kartı fraud tespit API'si.\n\n"
        "Kaggle Credit Card Fraud Detection dataset'i ile eğitilmiş "
        "ML modeli kullanarak anlık tahmin yapar."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS yapılandırması (dashboard ve dış istemciler için)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Production'da kısıtlayın
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Router'ları bağla
app.include_router(predict_router)
app.include_router(health_router)


# ============================================================
# Root endpoint
# ============================================================

@app.get("/", tags=["Root"])
async def root():
    """API kök endpoint'i — temel bilgi döndürür."""
    return {
        "service": "Fraud Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }
