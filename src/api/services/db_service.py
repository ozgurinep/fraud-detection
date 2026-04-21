"""
db_service.py — Veritabanı Servis Katmanı
============================================
API'den gelen işlem ve tahmin verilerini PostgreSQL'e yazar.
Dashboard sorguları için okuma fonksiyonları da içerir.
"""

import logging
from datetime import datetime, timedelta, timezone
from sqlalchemy.orm import Session
from sqlalchemy import func, desc

from src.database.models import Transaction, Prediction, SystemLog
from src.api.schemas.transaction import TransactionInput

logger = logging.getLogger(__name__)


# ============================================================
# Yazma işlemleri
# ============================================================

def save_transaction(
    db: Session,
    transaction_input: TransactionInput,
) -> Transaction:
    """
    Yeni bir transaction'ı veritabanına kaydeder.

    Args:
        db: SQLAlchemy session
        transaction_input: Pydantic input şeması

    Returns:
        Kaydedilen Transaction ORM nesnesi
    """
    txn = Transaction(**transaction_input.to_db_dict())
    db.add(txn)
    db.flush()  # transaction_id'yi almak için flush (commit değil)

    logger.debug(f"Transaction kaydedildi: {txn.transaction_id}")
    return txn


def save_prediction(
    db: Session,
    transaction: Transaction,
    prediction_result: dict,
) -> Prediction:
    """
    Model tahmin sonucunu veritabanına kaydeder.

    Args:
        db: SQLAlchemy session
        transaction: İlişkili Transaction ORM nesnesi
        prediction_result: ModelService.predict() çıktısı

    Returns:
        Kaydedilen Prediction ORM nesnesi
    """
    # Değerlendirme alanlarını hesapla
    is_correct = None
    is_false_positive = None
    is_false_negative = None

    if transaction.actual_class is not None:
        predicted = prediction_result["predicted_class"]
        actual = transaction.actual_class
        is_correct = predicted == actual
        is_false_positive = (predicted == 1) and (actual == 0)
        is_false_negative = (predicted == 0) and (actual == 1)

    pred = Prediction(
        transaction_id=transaction.transaction_id,
        predicted_class=prediction_result["predicted_class"],
        fraud_probability=prediction_result["fraud_probability"],
        model_version=prediction_result["model_version"],
        processing_time_ms=prediction_result["processing_time_ms"],
        is_correct=is_correct,
        is_false_positive=is_false_positive,
        is_false_negative=is_false_negative,
    )

    db.add(pred)
    db.commit()
    db.refresh(pred)

    logger.debug(
        f"Prediction kaydedildi: {transaction.transaction_id} → "
        f"class={pred.predicted_class}, prob={pred.fraud_probability:.4f}"
    )
    return pred


def log_system_event(
    db: Session,
    level: str,
    component: str,
    message: str,
) -> None:
    """
    Sistem olayını veritabanına loglar.

    Args:
        db: SQLAlchemy session
        level: Log seviyesi (INFO, WARNING, ERROR)
        component: Bileşen adı (api, simulator, dashboard)
        message: Log mesajı
    """
    log = SystemLog(level=level, component=component, message=message)
    db.add(log)
    db.commit()


# ============================================================
# Okuma işlemleri (Dashboard & Stats için)
# ============================================================

def get_stats(db: Session, minutes: int = 60) -> dict:
    """
    Son N dakikanın tahmin istatistiklerini döndürür.

    Args:
        db: SQLAlchemy session
        minutes: Zaman penceresi (dakika)

    Returns:
        İstatistik dict'i
    """
    since = datetime.now(timezone.utc) - timedelta(minutes=minutes)

    # Toplam tahmin sayısı
    total = db.query(func.count(Prediction.id)).filter(
        Prediction.predicted_at >= since
    ).scalar() or 0

    # Fraud sayısı
    frauds = db.query(func.count(Prediction.id)).filter(
        Prediction.predicted_at >= since,
        Prediction.predicted_class == 1,
    ).scalar() or 0

    # Fraud oranı
    fraud_rate = (frauds / total * 100) if total > 0 else 0.0

    # Ortalama fraud olasılığı
    avg_prob = db.query(func.avg(Prediction.fraud_probability)).filter(
        Prediction.predicted_at >= since,
    ).scalar()

    # Ortalama processing time
    avg_time = db.query(func.avg(Prediction.processing_time_ms)).filter(
        Prediction.predicted_at >= since,
    ).scalar()

    return {
        "total_transactions": total,
        "total_frauds": frauds,
        "fraud_rate": round(fraud_rate, 4),
        "avg_fraud_probability": round(float(avg_prob), 4) if avg_prob else None,
        "avg_processing_time_ms": round(float(avg_time), 2) if avg_time else None,
        "time_window_minutes": minutes,
    }


def get_recent_predictions(db: Session, limit: int = 50) -> list[dict]:
    """
    Son N tahmini döndürür (dashboard tablosu için).

    Args:
        db: SQLAlchemy session
        limit: Döndürülecek kayıt sayısı

    Returns:
        Dict listesi
    """
    results = (
        db.query(Prediction, Transaction.amount, Transaction.actual_class)
        .join(Transaction, Prediction.transaction_id == Transaction.transaction_id)
        .order_by(desc(Prediction.predicted_at))
        .limit(limit)
        .all()
    )

    return [
        {
            "transaction_id": str(pred.transaction_id),
            "predicted_at": pred.predicted_at.isoformat() if pred.predicted_at else None,
            "amount": float(amount) if amount else 0,
            "predicted_class": pred.predicted_class,
            "fraud_probability": pred.fraud_probability,
            "processing_time_ms": pred.processing_time_ms,
            "actual_class": actual_class,
            "is_correct": pred.is_correct,
        }
        for pred, amount, actual_class in results
    ]
