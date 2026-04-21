"""
prediction.py — Prediction Response Pydantic Şeması
======================================================
POST /predict endpoint'inin döndürdüğü yanıt şeması.
"""

from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    """
    Fraud tahmin sonucu response şeması.
    """

    transaction_id: str = Field(..., description="İşlem UUID'si")
    predicted_class: int = Field(..., description="Tahmin: 0=normal, 1=fraud")
    fraud_probability: float = Field(..., description="Fraud olasılığı (0-1)")
    is_fraud: bool = Field(..., description="Fraud mu? (predicted_class == 1)")
    model_version: str = Field(..., description="Kullanılan model versiyonu")
    processing_time_ms: float = Field(..., description="Tahmin süresi (ms)")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "transaction_id": "550e8400-e29b-41d4-a716-446655440000",
                    "predicted_class": 1,
                    "fraud_probability": 0.9341,
                    "is_fraud": True,
                    "model_version": "xgboost-v1.0",
                    "processing_time_ms": 12.4,
                }
            ]
        }
    }


class HealthResponse(BaseModel):
    """GET /health endpoint response şeması."""

    status: str = Field(..., description="API durumu")
    model_loaded: bool = Field(..., description="Model yüklendi mi?")
    model_version: str = Field(None, description="Yüklü model versiyonu")
    database_connected: bool = Field(..., description="DB bağlı mı?")


class StatsResponse(BaseModel):
    """GET /stats endpoint response şeması."""

    total_transactions: int = Field(..., description="Toplam işlem sayısı")
    total_frauds: int = Field(..., description="Tespit edilen fraud sayısı")
    fraud_rate: float = Field(..., description="Fraud oranı (%)")
    avg_fraud_probability: float = Field(None, description="Ortalama fraud olasılığı")
    avg_processing_time_ms: float = Field(None, description="Ortalama tahmin süresi (ms)")
    time_window_minutes: int = Field(..., description="İstatistik zaman penceresi (dk)")
