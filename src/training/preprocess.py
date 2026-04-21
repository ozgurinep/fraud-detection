"""
preprocess.py — Veri Ön İşleme Modülü
=======================================
Kaggle Credit Card Fraud Detection dataset'ini yükler, temizler,
feature engineering uygular ve train/test split yapar.

Özellikler:
- Time → time_of_day dönüşümü (saniye cinsinden günün saati)
- Amount → RobustScaler ile ölçekleme (outlier'lara dayanıklı)
- Stratified train/test split (%80 / %20)
- Scaler objesini models/ altına kaydetme
"""

import os
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import joblib

# Logger yapılandırması
logger = logging.getLogger(__name__)


def load_raw_data(raw_path: str = "data/raw/creditcard.csv") -> pd.DataFrame:
    """
    Ham Kaggle CSV dosyasını yükler.

    Args:
        raw_path: creditcard.csv dosyasının yolu

    Returns:
        Yüklenen DataFrame

    Raises:
        FileNotFoundError: Dosya bulunamazsa
    """
    if not os.path.exists(raw_path):
        raise FileNotFoundError(
            f"Ham veri dosyası bulunamadı: {raw_path}\n"
            "Lütfen önce 'bash scripts/download_data.sh' komutunu çalıştırın."
        )

    logger.info(f"Ham veri yükleniyor: {raw_path}")
    df = pd.read_csv(raw_path)
    logger.info(f"Yüklenen veri boyutu: {df.shape}")
    logger.info(f"Sınıf dağılımı:\n{df['Class'].value_counts().to_string()}")

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering uygular:
    - Time → time_of_day: Günün hangi saatinde olduğunu belirten saniye değeri
    - Orijinal Time kolonu düşürülür

    Args:
        df: Ham DataFrame

    Returns:
        Feature engineering uygulanmış DataFrame
    """
    df = df.copy()

    # Time → time_of_day dönüşümü (86400 = 24 * 60 * 60 saniye)
    df["time_of_day"] = df["Time"] % 86400
    df.drop(columns=["Time"], inplace=True)

    logger.info("Feature engineering tamamlandı: Time → time_of_day")
    return df


def scale_features(
    df: pd.DataFrame,
    scaler_path: str = "models/scaler.pkl",
    fit: bool = True,
    scaler: RobustScaler = None,
) -> tuple[pd.DataFrame, RobustScaler]:
    """
    Amount ve time_of_day kolonlarını RobustScaler ile ölçekler.

    Args:
        df: DataFrame
        scaler_path: Scaler'ın kaydedileceği yol
        fit: True ise yeni scaler fit edilir, False ise mevcut scaler kullanılır
        scaler: Önceden fit edilmiş scaler (fit=False ise gerekli)

    Returns:
        (Ölçeklenmiş DataFrame, Kullanılan scaler)
    """
    df = df.copy()
    cols_to_scale = ["Amount", "time_of_day"]

    if fit:
        scaler = RobustScaler()
        df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])

        # Scaler'ı kaydet
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        joblib.dump(scaler, scaler_path)
        logger.info(f"Scaler kaydedildi: {scaler_path}")
    else:
        if scaler is None:
            raise ValueError("fit=False ise scaler parametresi gereklidir.")
        df[cols_to_scale] = scaler.transform(df[cols_to_scale])

    logger.info(f"Ölçekleme tamamlandı: {cols_to_scale}")
    return df, scaler


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Veriyi train ve test setlerine ayırır (stratified).

    Args:
        df: Tam DataFrame (features + Class)
        test_size: Test seti oranı
        random_state: Rastgelelik seed'i

    Returns:
        (train_df, test_df)
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["Class"],
    )

    logger.info(
        f"Train/test split tamamlandı: "
        f"Train={train_df.shape}, Test={test_df.shape}"
    )
    logger.info(f"Train sınıf dağılımı:\n{train_df['Class'].value_counts().to_string()}")
    logger.info(f"Test sınıf dağılımı:\n{test_df['Class'].value_counts().to_string()}")

    return train_df, test_df


def save_processed_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str = "data/processed",
) -> dict[str, str]:
    """
    İşlenmiş train ve test setlerini CSV olarak kaydeder.

    Args:
        train_df: Train DataFrame
        test_df: Test DataFrame
        output_dir: Çıktı klasörü

    Returns:
        Kaydedilen dosya yolları dict'i
    """
    os.makedirs(output_dir, exist_ok=True)

    paths = {
        "train": os.path.join(output_dir, "train.csv"),
        "test": os.path.join(output_dir, "test.csv"),
    }

    train_df.to_csv(paths["train"], index=False)
    test_df.to_csv(paths["test"], index=False)

    logger.info(f"Train seti kaydedildi: {paths['train']} ({len(train_df)} satır)")
    logger.info(f"Test seti kaydedildi: {paths['test']} ({len(test_df)} satır)")

    return paths


def run_preprocessing(
    raw_path: str = "data/raw/creditcard.csv",
    output_dir: str = "data/processed",
    scaler_path: str = "models/scaler.pkl",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Tüm preprocessing pipeline'ını çalıştırır:
    1. Ham veriyi yükle
    2. Feature engineering uygula
    3. Train/test split
    4. Train set'i ölçekle (scaler fit)
    5. Test set'i ölçekle (scaler transform)
    6. CSV olarak kaydet

    Args:
        raw_path: Ham CSV yolu
        output_dir: İşlenmiş veri çıktı klasörü
        scaler_path: Scaler kayıt yolu
        test_size: Test seti oranı
        random_state: Rastgelelik seed'i

    Returns:
        Sonuçları içeren dict:
        {
            "train_shape": tuple,
            "test_shape": tuple,
            "class_distribution": dict,
            "paths": dict,
            "scaler_path": str,
        }
    """
    logger.info("=" * 60)
    logger.info("PREPROCESSING PIPELINE BAŞLATILIYOR")
    logger.info("=" * 60)

    # 1. Yükle
    df = load_raw_data(raw_path)

    # 2. Feature engineering
    df = engineer_features(df)

    # 3. Split
    train_df, test_df = split_data(df, test_size=test_size, random_state=random_state)

    # 4-5. Ölçekle
    train_df, scaler = scale_features(train_df, scaler_path=scaler_path, fit=True)
    test_df, _ = scale_features(test_df, fit=False, scaler=scaler)

    # 6. Kaydet
    paths = save_processed_data(train_df, test_df, output_dir=output_dir)

    results = {
        "train_shape": train_df.shape,
        "test_shape": test_df.shape,
        "class_distribution": {
            "train": train_df["Class"].value_counts().to_dict(),
            "test": test_df["Class"].value_counts().to_dict(),
        },
        "paths": paths,
        "scaler_path": scaler_path,
    }

    logger.info("=" * 60)
    logger.info("PREPROCESSING PIPELINE TAMAMLANDI")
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
    run_preprocessing()
