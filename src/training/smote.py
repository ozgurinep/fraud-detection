"""
smote.py — SMOTE (Synthetic Minority Over-sampling Technique) Modülü
=====================================================================
Train set üzerinde SMOTE uygulayarak sınıf dengesizliğini giderir.

Kurallar:
- SMOTE yalnızca TRAIN set'e uygulanır — test seti DOKUNULMAZ
- Uygulama öncesi ve sonrası sınıf dağılımı loglanır
- SMOTE sonrası veri train_resampled.csv olarak kaydedilir
"""

import os
import logging
import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE

# Logger yapılandırması
logger = logging.getLogger(__name__)


def apply_smote(
    train_df: pd.DataFrame,
    target_col: str = "Class",
    random_state: int = 42,
    sampling_strategy: str = "minority",
) -> pd.DataFrame:
    """
    Train set'e SMOTE uygular.

    Args:
        train_df: Train DataFrame (features + target)
        target_col: Hedef değişken kolonu
        random_state: Rastgelelik seed'i
        sampling_strategy: SMOTE örnekleme stratejisi

    Returns:
        SMOTE uygulanmış DataFrame
    """
    # Önceki dağılım
    before_dist = train_df[target_col].value_counts()
    logger.info(f"SMOTE ÖNCESİ sınıf dağılımı:\n{before_dist.to_string()}")

    # Feature / target ayırma
    X = train_df.drop(columns=[target_col])
    y = train_df[target_col]

    # SMOTE uygula
    smote = SMOTE(
        random_state=random_state,
        sampling_strategy=sampling_strategy,
    )
    X_resampled, y_resampled = smote.fit_resample(X, y)

    # DataFrame'e geri dönüştür
    resampled_df = pd.DataFrame(X_resampled, columns=X.columns)
    resampled_df[target_col] = y_resampled

    # Sonraki dağılım
    after_dist = resampled_df[target_col].value_counts()
    logger.info(f"SMOTE SONRASI sınıf dağılımı:\n{after_dist.to_string()}")
    logger.info(
        f"Veri boyutu değişimi: {len(train_df)} → {len(resampled_df)} "
        f"(+{len(resampled_df) - len(train_df)} sentetik örnek)"
    )

    return resampled_df


def save_resampled_data(
    resampled_df: pd.DataFrame,
    output_path: str = "data/processed/train_resampled.csv",
) -> str:
    """
    SMOTE uygulanmış veriyi CSV olarak kaydeder.

    Args:
        resampled_df: SMOTE sonrası DataFrame
        output_path: Çıktı dosya yolu

    Returns:
        Kaydedilen dosya yolu
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    resampled_df.to_csv(output_path, index=False)
    logger.info(f"SMOTE veriseti kaydedildi: {output_path} ({len(resampled_df)} satır)")
    return output_path


def run_smote(
    train_path: str = "data/processed/train.csv",
    output_path: str = "data/processed/train_resampled.csv",
    target_col: str = "Class",
    random_state: int = 42,
    sampling_strategy: str = "minority",
) -> dict:
    """
    SMOTE pipeline'ını çalıştırır:
    1. Train CSV'yi yükle
    2. SMOTE uygula
    3. Resampled veriyi kaydet

    Args:
        train_path: Preprocessed train set yolu
        output_path: SMOTE çıktı yolu
        target_col: Hedef değişken kolonu
        random_state: Rastgelelik seed'i
        sampling_strategy: SMOTE stratejisi

    Returns:
        Sonuçları içeren dict
    """
    logger.info("=" * 60)
    logger.info("SMOTE PIPELINE BAŞLATILIYOR")
    logger.info("=" * 60)

    # 1. Yükle
    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Train dosyası bulunamadı: {train_path}\n"
            "Lütfen önce preprocessing pipeline'ını çalıştırın."
        )

    train_df = pd.read_csv(train_path)
    logger.info(f"Train set yüklendi: {train_df.shape}")

    # 2. SMOTE uygula
    resampled_df = apply_smote(
        train_df,
        target_col=target_col,
        random_state=random_state,
        sampling_strategy=sampling_strategy,
    )

    # 3. Kaydet
    saved_path = save_resampled_data(resampled_df, output_path=output_path)

    results = {
        "original_shape": train_df.shape,
        "resampled_shape": resampled_df.shape,
        "synthetic_samples": len(resampled_df) - len(train_df),
        "class_distribution": {
            "before": train_df[target_col].value_counts().to_dict(),
            "after": resampled_df[target_col].value_counts().to_dict(),
        },
        "output_path": saved_path,
    }

    logger.info("=" * 60)
    logger.info("SMOTE PIPELINE TAMAMLANDI")
    logger.info(f"Sonuçlar: {results}")
    logger.info("=" * 60)

    return results


# ============================================================
# Doğrudan çalıştırma
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run_smote()
