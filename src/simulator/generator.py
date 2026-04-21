"""
generator.py — Perturbation Tabanlı Transaction Generator
=============================================================
Gerçek Kaggle verisinden satır örnekleyip kontrollü gürültü ekler.

Strateji:
1. Gerçek CSV'den rastgele satır seç (korelasyonlar korunur)
2. Her feature'a küçük Gaussian gürültü ekle (benzet ama aynısı yapma)
3. Gürültü seviyesi ayarlanabilir (noise_level parametresi)

Bu sayede:
- V1-V28 arası korelasyonlar korunur ✓
- Model eğitim verisinin birebir kopyasını görmez ✓
- Doğal olarak bazen doğru bazen yanlış tahmin eder ✓
"""

import os
import logging
import random
import numpy as np
import pandas as pd
from typing import Optional

logger = logging.getLogger(__name__)


# ============================================================
# Gürültü Seviyesi
# ============================================================
# 0.0 = gürültü yok (birebir kopya)
# 0.05 = düşük gürültü (çok benzer, nadiren kaçırır)
# 0.10 = orta gürültü (benzer, bazen kaçırır) ← önerilen
# 0.20 = yüksek gürültü (farklılaşmış, daha çok kaçırır)

DEFAULT_NOISE_LEVEL = float(os.getenv("SIMULATOR_NOISE_LEVEL", "0.10"))


# ============================================================
# Veri Havuzu
# ============================================================

class _DataPool:
    """
    CSV'den okunan gerçek verinin bellekte tutulduğu havuz.
    Her feature için standart sapmayı da hesaplar (gürültü ölçekleme için).
    """

    def __init__(self):
        self._normal_pool: Optional[pd.DataFrame] = None
        self._fraud_pool: Optional[pd.DataFrame] = None
        self._feature_stds: Optional[dict] = None  # Her feature'ın std'si
        self._is_loaded: bool = False
        self._v_columns = [f"V{i}" for i in range(1, 29)]

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    def load(self, csv_path: str = None) -> bool:
        """CSV'den gerçek veriyi yükler ve feature standart sapmalarını hesaplar."""
        if self._is_loaded:
            return True

        search_paths = [
            csv_path,
            os.getenv("SIMULATOR_DATA_PATH"),
            "data/raw/creditcard.csv",
            "./data/raw/creditcard.csv",
            "../data/raw/creditcard.csv",
        ]

        found_path = None
        for path in search_paths:
            if path and os.path.exists(path):
                found_path = path
                break

        if found_path is None:
            logger.warning(
                "Gercek veri dosyasi bulunamadi! "
                "Fallback: istatistiksel uretim kullanilacak."
            )
            return False

        logger.info(f"Gercek veri yukleniyor: {found_path}")
        df = pd.read_csv(found_path)
        logger.info(f"Toplam satir: {len(df):,}")

        # Normal ve fraud ayır
        self._normal_pool = df[df["Class"] == 0].reset_index(drop=True)
        self._fraud_pool = df[df["Class"] == 1].reset_index(drop=True)

        # Her feature'ın standart sapmasını hesapla (gürültü ölçekleme için)
        feature_cols = self._v_columns + ["Amount", "Time"]
        self._feature_stds = {}
        for col in feature_cols:
            self._feature_stds[col] = float(df[col].std())

        logger.info(
            f"Veri havuzu hazir -- "
            f"Normal: {len(self._normal_pool):,}, "
            f"Fraud: {len(self._fraud_pool):,}"
        )

        self._is_loaded = True
        return True

    def sample(self, is_fraud: bool, noise_level: float) -> dict:
        """
        Gerçek satır örnekle + gürültü ekle.

        Fraud işlemler için ek mekanizma:
        - Bazı fraud'lar "borderline" olur (normal pattern'e yaklaştırılır)
        - Bu, modelin bazen doğru bazen yanlış tahmin etmesini sağlar

        Args:
            is_fraud: True ise fraud havuzundan örnekle
            noise_level: Gürültü seviyesi (0.0 - 1.0)

        Returns:
            TransactionInput şemasına uygun dict
        """
        pool = self._fraud_pool if is_fraud else self._normal_pool
        row = pool.sample(n=1).iloc[0]

        # Fraud işlemler için: bazen normal pattern'e yaklaştır (borderline)
        blend_with_normal = False
        normal_row = None
        blend_ratio = 0.0

        if is_fraud:
            # %40 ihtimalle borderline fraud üret
            if random.random() < 0.20:
                blend_with_normal = True
                normal_row = self._normal_pool.sample(n=1).iloc[0]
                # 0.2 - 0.5 arası blend (fraud feature'larını yumuşat)
                blend_ratio = random.uniform(0.2, 0.4)

        # Fraud için daha yüksek gürültü
        effective_noise = noise_level * 2.5 if is_fraud else noise_level

        # V1-V28 feature'larına gürültü ekle
        v_features = {}
        for i in range(1, 29):
            col = f"V{i}"
            original = float(row[col])

            # Borderline: fraud ve normal arasını karıştır
            if blend_with_normal and normal_row is not None:
                normal_val = float(normal_row[col])
                original = original * (1 - blend_ratio) + normal_val * blend_ratio

            std = self._feature_stds[col]
            noise = effective_noise * std * np.random.randn()
            v_features[f"v{i}"] = round(original + noise, 6)

        # Amount
        original_amount = float(row["Amount"])
        amount_noise = noise_level * original_amount * np.random.randn() * 0.3
        amount = round(max(0.01, original_amount + amount_noise), 2)

        # Time
        original_time = float(row["Time"])
        time_noise = noise_level * 3600 * np.random.randn()
        time_seconds = round(max(0, original_time + time_noise), 2)

        return {
            "time_seconds": time_seconds,
            "amount": amount,
            **v_features,
            "actual_class": 1 if is_fraud else 0,
        }


# Global singleton
_data_pool = _DataPool()


def _ensure_pool_loaded() -> bool:
    if not _data_pool.is_loaded:
        return _data_pool.load()
    return True


# ============================================================
# Fallback: İstatistiksel Üretim (CSV yoksa)
# ============================================================

NORMAL_STATS = {
    "amount": {"mean": 88.29, "std": 250.11},
    "time_seconds": {"mean": 94838.20, "std": 47484.02},
    "v_means": [
        1.9e-15, 5.6e-16, -8.8e-16, 1.4e-15, -1.6e-15, -1.7e-15, -1.3e-16,
        1.4e-16, -5.3e-16, 1.8e-15, 7.5e-16, -1.2e-15, 7.9e-16, 1.1e-15,
        4.9e-16, 1.1e-15, -6.4e-16, -1.2e-16, -1.6e-16, 3.7e-16, 1.6e-16,
        -3.6e-16, 2.7e-16, 8.4e-17, 5.4e-16, -3.7e-16, -6.0e-17, 1.5e-16,
    ],
    "v_stds": [
        1.96, 1.65, 1.52, 1.42, 1.38, 1.33, 1.24, 1.19, 1.10,
        1.09, 1.02, 1.00, 0.99, 0.96, 0.92, 0.88, 0.85, 0.84,
        0.81, 0.77, 0.73, 0.73, 0.62, 0.61, 0.52, 0.48, 0.40, 0.33,
    ],
}

FRAUD_STATS = {
    "amount": {"mean": 122.21, "std": 256.68},
    "time_seconds": {"mean": 80746.81, "std": 47835.37},
    "v_means": [
        -4.77, 3.58, -7.03, 4.54, -3.26, -1.46, -5.57, 0.57, -2.21,
        -5.39, 3.60, -5.86, 0.29, -8.44, 0.13, -4.13, -4.78, -1.72,
        1.04, -0.37, 0.74, -0.32, -0.13, -0.12, -0.06, 0.11, 0.32, 0.11,
    ],
    "v_stds": [
        3.59, 3.30, 3.38, 2.72, 3.30, 1.69, 3.01, 5.87, 2.08,
        3.39, 2.85, 2.14, 1.26, 4.31, 1.02, 3.29, 3.83, 2.10,
        1.54, 0.60, 0.86, 0.82, 0.53, 0.50, 0.44, 0.65, 1.23, 0.40,
    ],
}


def _generate_statistical(is_fraud: bool) -> dict:
    """Fallback: istatistiksel uretim (CSV yoksa)."""
    stats = FRAUD_STATS if is_fraud else NORMAL_STATS
    time_seconds = max(0, np.random.normal(
        stats["time_seconds"]["mean"], stats["time_seconds"]["std"]
    ))
    amount = round(abs(np.random.normal(
        stats["amount"]["mean"], stats["amount"]["std"]
    )), 2)
    amount = max(0.01, min(amount, 30000.0))

    v_features = {}
    for i in range(28):
        v_features[f"v{i + 1}"] = round(float(
            np.random.normal(stats["v_means"][i], stats["v_stds"][i])
        ), 6)

    return {
        "time_seconds": round(float(time_seconds), 2),
        "amount": amount,
        **v_features,
        "actual_class": 1 if is_fraud else 0,
    }


# ============================================================
# Public API
# ============================================================

def generate_transaction(
    is_fraud: bool = False,
    time_seconds: float = None,
    noise_level: float = None,
) -> dict:
    """
    Tek bir kredi kartı işlemi üretir.

    Yaklaşım: Gerçek satır + kontrollü gürültü (perturbation).
    Korelasyonlar korunur ama birebir kopya olmaz.

    Args:
        is_fraud: True ise fraud örnekle
        time_seconds: Özel zaman (None ise veriden)
        noise_level: Gürültü seviyesi (None ise env/default)

    Returns:
        TransactionInput şemasına uygun dict
    """
    if noise_level is None:
        noise_level = DEFAULT_NOISE_LEVEL

    # Gerçek veriden perturbation
    if _ensure_pool_loaded():
        txn = _data_pool.sample(is_fraud=is_fraud, noise_level=noise_level)
    else:
        txn = _generate_statistical(is_fraud)

    if time_seconds is not None:
        txn["time_seconds"] = time_seconds

    return txn


def generate_batch(
    count: int = 10,
    fraud_ratio: float = 0.002,
    noise_level: float = None,
) -> list[dict]:
    """
    Toplu işlem üretir.

    Args:
        count: Üretilecek işlem sayısı
        fraud_ratio: Fraud oranı (0-1)
        noise_level: Gürültü seviyesi

    Returns:
        Transaction dict'lerinin listesi
    """
    transactions = []
    fraud_count = max(1, int(count * fraud_ratio))
    normal_count = count - fraud_count

    for _ in range(normal_count):
        transactions.append(generate_transaction(
            is_fraud=False, noise_level=noise_level
        ))

    for _ in range(fraud_count):
        transactions.append(generate_transaction(
            is_fraud=True, noise_level=noise_level
        ))

    random.shuffle(transactions)

    source = "perturbation" if _data_pool.is_loaded else "istatistiksel"
    nl = noise_level or DEFAULT_NOISE_LEVEL
    logger.info(
        f"{count} islem uretildi ({source}, noise={nl:.2f}): "
        f"{normal_count} normal, {fraud_count} fraud"
    )

    return transactions
