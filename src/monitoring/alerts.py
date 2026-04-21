"""
alerts.py — Eşik Aşımı Kontrolleri (Opsiyonel)
==================================================
Belirli koşullar sağlandığında uyarı tetikler.
Dashboard'da görsel uyarılar göstermek için kullanılır.
"""

import logging
from datetime import datetime, timedelta, timezone
from sqlalchemy.orm import Session
from sqlalchemy import func

from src.database.models import Prediction

logger = logging.getLogger(__name__)


# ============================================================
# Eşik değerleri
# ============================================================

DEFAULT_THRESHOLDS = {
    "fraud_rate_warning": 5.0,       # %5 fraud oranı → uyarı
    "fraud_rate_critical": 15.0,     # %15 fraud oranı → kritik
    "avg_latency_warning": 50.0,     # 50ms ortalama latency → uyarı
    "avg_latency_critical": 100.0,   # 100ms → kritik
    "false_negative_limit": 5,       # 5 false negative → kritik
    "no_traffic_minutes": 5,         # 5 dakika işlem yok → uyarı
}


def check_alerts(
    db: Session,
    minutes: int = 10,
    thresholds: dict = None,
) -> list[dict]:
    """
    Tüm alert kurallarını kontrol eder.

    Args:
        db: SQLAlchemy session
        minutes: Kontrol edilecek zaman penceresi
        thresholds: Eşik değerleri (None ise varsayılan)

    Returns:
        Alert listesi: [{"level": "warning|critical", "message": str, "metric": str}]
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    alerts = []
    since = datetime.now(timezone.utc) - timedelta(minutes=minutes)

    # Toplam tahmin
    total = db.query(func.count(Prediction.id)).filter(
        Prediction.predicted_at >= since
    ).scalar() or 0

    # İşlem yok kontrolü
    if total == 0:
        alerts.append({
            "level": "warning",
            "message": f"Son {minutes} dakikada hiç işlem yok!",
            "metric": "no_traffic",
        })
        return alerts  # Başka metrik hesaplanamaz

    # Fraud oranı
    frauds = db.query(func.count(Prediction.id)).filter(
        Prediction.predicted_at >= since,
        Prediction.predicted_class == 1,
    ).scalar() or 0
    fraud_rate = frauds / total * 100

    if fraud_rate >= thresholds["fraud_rate_critical"]:
        alerts.append({
            "level": "critical",
            "message": f"🚨 Fraud oranı kritik seviyede: {fraud_rate:.1f}%",
            "metric": "fraud_rate",
        })
    elif fraud_rate >= thresholds["fraud_rate_warning"]:
        alerts.append({
            "level": "warning",
            "message": f"⚠️ Fraud oranı yüksek: {fraud_rate:.1f}%",
            "metric": "fraud_rate",
        })

    # Ortalama latency
    avg_latency = db.query(func.avg(Prediction.processing_time_ms)).filter(
        Prediction.predicted_at >= since,
    ).scalar()

    if avg_latency:
        avg_latency = float(avg_latency)
        if avg_latency >= thresholds["avg_latency_critical"]:
            alerts.append({
                "level": "critical",
                "message": f"🚨 Tahmin süresi çok yüksek: {avg_latency:.1f}ms",
                "metric": "latency",
            })
        elif avg_latency >= thresholds["avg_latency_warning"]:
            alerts.append({
                "level": "warning",
                "message": f"⚠️ Tahmin süresi yüksek: {avg_latency:.1f}ms",
                "metric": "latency",
            })

    # False negative sayısı
    fn_count = db.query(func.count(Prediction.id)).filter(
        Prediction.predicted_at >= since,
        Prediction.is_false_negative == True,
    ).scalar() or 0

    if fn_count >= thresholds["false_negative_limit"]:
        alerts.append({
            "level": "critical",
            "message": f"🚨 {fn_count} fraud işlem kaçırıldı (false negative)!",
            "metric": "false_negatives",
        })

    return alerts
