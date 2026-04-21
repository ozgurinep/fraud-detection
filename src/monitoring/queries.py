"""
queries.py — Dashboard Veritabanı Sorguları
===============================================
Streamlit dashboard için PostgreSQL sorguları.
Tüm fonksiyonlar SQLAlchemy session alır ve pandas DataFrame döndürür.
"""

import logging
from datetime import datetime, timedelta, timezone
import pandas as pd
from sqlalchemy.orm import Session
from sqlalchemy import func, desc, case, text, and_

from src.database.models import Transaction, Prediction, ModelMetric

logger = logging.getLogger(__name__)


def get_summary_stats(db: Session, minutes: int = 60) -> dict:
    """
    Dashboard özet kartları için istatistikler.

    Args:
        db: SQLAlchemy session
        minutes: Zaman penceresi (dakika)

    Returns:
        {
            "total_transactions": int,
            "total_frauds": int,
            "fraud_rate": float,
            "avg_fraud_probability": float,
            "avg_processing_time_ms": float,
            "correct_predictions": int,
            "accuracy": float,
        }
    """
    since = datetime.now(timezone.utc) - timedelta(minutes=minutes)

    total = db.query(func.count(Prediction.id)).filter(
        Prediction.predicted_at >= since
    ).scalar() or 0

    frauds = db.query(func.count(Prediction.id)).filter(
        Prediction.predicted_at >= since,
        Prediction.predicted_class == 1,
    ).scalar() or 0

    avg_prob = db.query(func.avg(Prediction.fraud_probability)).filter(
        Prediction.predicted_at >= since,
    ).scalar()

    avg_time = db.query(func.avg(Prediction.processing_time_ms)).filter(
        Prediction.predicted_at >= since,
    ).scalar()

    correct = db.query(func.count(Prediction.id)).filter(
        Prediction.predicted_at >= since,
        Prediction.is_correct == True,
    ).scalar() or 0

    evaluated = db.query(func.count(Prediction.id)).filter(
        Prediction.predicted_at >= since,
        Prediction.is_correct.isnot(None),
    ).scalar() or 0

    return {
        "total_transactions": total,
        "total_frauds": frauds,
        "fraud_rate": round(frauds / total * 100, 2) if total > 0 else 0.0,
        "avg_fraud_probability": round(float(avg_prob), 4) if avg_prob else 0.0,
        "avg_processing_time_ms": round(float(avg_time), 2) if avg_time else 0.0,
        "correct_predictions": correct,
        "accuracy": round(correct / evaluated * 100, 2) if evaluated > 0 else 0.0,
    }


def get_time_series(db: Session, minutes: int = 30) -> pd.DataFrame:
    """
    Dakika bazında işlem ve fraud sayısı zaman serisi.

    Returns:
        DataFrame: minute, total_count, fraud_count kolonları
    """
    since = datetime.now(timezone.utc) - timedelta(minutes=minutes)

    query = (
        db.query(
            func.date_trunc("minute", Prediction.predicted_at).label("minute"),
            func.count(Prediction.id).label("total_count"),
            func.sum(
                case(
                    (Prediction.predicted_class == 1, 1),
                    else_=0
                )
            ).label("fraud_count"),
        )
        .filter(Prediction.predicted_at >= since)
        .group_by(func.date_trunc("minute", Prediction.predicted_at))
        .order_by(func.date_trunc("minute", Prediction.predicted_at))
    )

    results = query.all()

    if not results:
        return pd.DataFrame(columns=["minute", "total_count", "fraud_count"])

    df = pd.DataFrame(results, columns=["minute", "total_count", "fraud_count"])
    df["fraud_count"] = df["fraud_count"].astype(int)
    return df


def get_confusion_matrix_data(db: Session, minutes: int = 60) -> dict:
    """
    Gerçek etiket bilinen işlemler için confusion matrix verileri.

    Returns:
        {"tp": int, "tn": int, "fp": int, "fn": int}
    """
    since = datetime.now(timezone.utc) - timedelta(minutes=minutes)

    tp = db.query(func.count(Prediction.id)).filter(
        Prediction.predicted_at >= since,
        Prediction.is_correct == True,
        Prediction.predicted_class == 1,
    ).scalar() or 0

    tn = db.query(func.count(Prediction.id)).filter(
        Prediction.predicted_at >= since,
        Prediction.is_correct == True,
        Prediction.predicted_class == 0,
    ).scalar() or 0

    fp = db.query(func.count(Prediction.id)).filter(
        Prediction.predicted_at >= since,
        Prediction.is_false_positive == True,
    ).scalar() or 0

    fn = db.query(func.count(Prediction.id)).filter(
        Prediction.predicted_at >= since,
        Prediction.is_false_negative == True,
    ).scalar() or 0

    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def get_recent_transactions(db: Session, limit: int = 50) -> pd.DataFrame:
    """
    Son N işlem ve tahmin bilgilerini döndürür.

    Returns:
        DataFrame: transaction_id, predicted_at, amount, predicted_class,
                    fraud_probability, processing_time_ms, actual_class, is_correct
    """
    results = (
        db.query(
            Prediction.transaction_id,
            Prediction.predicted_at,
            Transaction.amount,
            Prediction.predicted_class,
            Prediction.fraud_probability,
            Prediction.processing_time_ms,
            Transaction.actual_class,
            Prediction.is_correct,
        )
        .join(Transaction, Prediction.transaction_id == Transaction.transaction_id)
        .order_by(desc(Prediction.predicted_at))
        .limit(limit)
        .all()
    )

    if not results:
        return pd.DataFrame(columns=[
            "transaction_id", "predicted_at", "amount", "predicted_class",
            "fraud_probability", "processing_time_ms", "actual_class", "is_correct",
        ])

    df = pd.DataFrame(results, columns=[
        "transaction_id", "predicted_at", "amount", "predicted_class",
        "fraud_probability", "processing_time_ms", "actual_class", "is_correct",
    ])

    # Formatlamalar
    df["transaction_id"] = df["transaction_id"].astype(str).str[:8]
    df["amount"] = df["amount"].astype(float)
    df["fraud_probability"] = df["fraud_probability"].round(4)

    return df


def get_fraud_probability_distribution(db: Session, minutes: int = 60) -> pd.DataFrame:
    """
    Fraud olasılıklarının dağılımı (histogram için).

    Returns:
        DataFrame: fraud_probability kolonu
    """
    since = datetime.now(timezone.utc) - timedelta(minutes=minutes)

    results = (
        db.query(Prediction.fraud_probability)
        .filter(Prediction.predicted_at >= since)
        .all()
    )

    if not results:
        return pd.DataFrame(columns=["fraud_probability"])

    return pd.DataFrame(results, columns=["fraud_probability"])


def get_model_info(db: Session) -> dict:
    """
    Kullanılan model bilgilerini döndürür.

    Returns:
        {"model_version": str, "latest_metrics": dict or None}
    """
    # En son tahmin'den model versiyonu
    latest_pred = (
        db.query(Prediction.model_version)
        .order_by(desc(Prediction.predicted_at))
        .first()
    )

    # En son eğitim metrikleri
    latest_metric = (
        db.query(ModelMetric)
        .order_by(desc(ModelMetric.recorded_at))
        .first()
    )

    return {
        "model_version": latest_pred[0] if latest_pred else "N/A",
        "latest_metrics": {
            "model_name": latest_metric.model_name,
            "f1_score": latest_metric.f1_score,
            "precision": latest_metric.precision_score,
            "recall": latest_metric.recall_score,
            "roc_auc": latest_metric.roc_auc,
        } if latest_metric else None,
    }
