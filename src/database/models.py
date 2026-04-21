"""
models.py — SQLAlchemy ORM Tablo Modelleri
============================================
PostgreSQL tablolarının Python ORM karşılıkları.
Tablolar: transactions, predictions, model_metrics, system_logs
"""

import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    Integer,
    SmallInteger,
    Float,
    Numeric,
    String,
    Text,
    Boolean,
    DateTime,
    ForeignKey,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from src.database.connection import Base


class Transaction(Base):
    """Simüle edilen veya gerçek kredi kartı işlemi."""

    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_id = Column(
        UUID(as_uuid=True),
        nullable=False,
        default=uuid.uuid4,
        unique=True,
        index=True,
    )
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )

    # İşlem özellikleri
    amount = Column(Numeric(12, 2), nullable=False)
    time_seconds = Column(Float, nullable=False)

    # PCA bileşenleri (V1-V28)
    v1 = Column(Float)
    v2 = Column(Float)
    v3 = Column(Float)
    v4 = Column(Float)
    v5 = Column(Float)
    v6 = Column(Float)
    v7 = Column(Float)
    v8 = Column(Float)
    v9 = Column(Float)
    v10 = Column(Float)
    v11 = Column(Float)
    v12 = Column(Float)
    v13 = Column(Float)
    v14 = Column(Float)
    v15 = Column(Float)
    v16 = Column(Float)
    v17 = Column(Float)
    v18 = Column(Float)
    v19 = Column(Float)
    v20 = Column(Float)
    v21 = Column(Float)
    v22 = Column(Float)
    v23 = Column(Float)
    v24 = Column(Float)
    v25 = Column(Float)
    v26 = Column(Float)
    v27 = Column(Float)
    v28 = Column(Float)

    # Gerçek etiket
    actual_class = Column(SmallInteger, nullable=True)

    # İlişki
    predictions = relationship("Prediction", back_populates="transaction")

    def __repr__(self):
        return (
            f"<Transaction(id={self.id}, "
            f"transaction_id={self.transaction_id}, "
            f"amount={self.amount}, "
            f"actual_class={self.actual_class})>"
        )

    def get_feature_dict(self) -> dict:
        """V1-V28, Amount ve time_seconds feature'larını dict olarak döndürür."""
        return {
            "time_seconds": self.time_seconds,
            "amount": float(self.amount),
            **{f"v{i}": getattr(self, f"v{i}") for i in range(1, 29)},
        }


class Prediction(Base):
    """Model tahmin sonucu."""

    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_id = Column(
        UUID(as_uuid=True),
        ForeignKey("transactions.transaction_id"),
        nullable=False,
        index=True,
    )
    predicted_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )

    # Model çıktıları
    predicted_class = Column(SmallInteger, nullable=False)
    fraud_probability = Column(Float, nullable=False)
    model_version = Column(String(64), nullable=True)

    # Performans
    processing_time_ms = Column(Float, nullable=True)

    # Değerlendirme
    is_correct = Column(Boolean, nullable=True)
    is_false_positive = Column(Boolean, nullable=True)
    is_false_negative = Column(Boolean, nullable=True)

    # İlişki
    transaction = relationship("Transaction", back_populates="predictions")

    def __repr__(self):
        label = "FRAUD" if self.predicted_class == 1 else "NORMAL"
        return (
            f"<Prediction(id={self.id}, "
            f"transaction_id={self.transaction_id}, "
            f"class={label}, "
            f"prob={self.fraud_probability:.4f})>"
        )


class ModelMetric(Base):
    """Model eğitim metrikleri."""

    __tablename__ = "model_metrics"

    id = Column(Integer, primary_key=True, autoincrement=True)
    recorded_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )
    model_name = Column(String(64), nullable=False)
    model_version = Column(String(64), nullable=True)
    dataset_split = Column(String(16), nullable=True)

    # Sınıflandırma metrikleri
    accuracy = Column(Float)
    precision_score = Column(Float)
    recall_score = Column(Float)
    f1_score = Column(Float)
    roc_auc = Column(Float)
    avg_precision = Column(Float)

    # Confusion matrix bileşenleri
    true_positives = Column(Integer)
    true_negatives = Column(Integer)
    false_positives = Column(Integer)
    false_negatives = Column(Integer)

    notes = Column(Text, nullable=True)

    def __repr__(self):
        return (
            f"<ModelMetric(model={self.model_name}, "
            f"f1={self.f1_score:.4f}, "
            f"split={self.dataset_split})>"
        )


class SystemLog(Base):
    """Sistem olayları log kaydı."""

    __tablename__ = "system_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    logged_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )
    level = Column(String(16), nullable=False)
    component = Column(String(64), nullable=True)
    message = Column(Text, nullable=False)

    def __repr__(self):
        return (
            f"<SystemLog(level={self.level}, "
            f"component={self.component}, "
            f"msg={self.message[:50]})>"
        )
