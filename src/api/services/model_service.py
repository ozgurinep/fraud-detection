"""
model_service.py — ML Model Servis Katmanı
=============================================
Model yükleme, feature ölçekleme ve tahmin yapma işlemlerini yönetir.
Singleton pattern ile model hafızada bir kez yüklenir.
"""

import os
import time
import logging
import numpy as np
import joblib
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class ModelService:
    """
    ML model yükleme ve tahmin servisi.

    Singleton benzeri kullanım — FastAPI lifespan'da bir kez oluşturulur,
    dependencies.py üzerinden tüm endpoint'lere inject edilir.
    """

    def __init__(self):
        self.model = None
        self.scaler = None
        self.model_version: str = "unknown"
        self._is_loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        """Model yüklü mü?"""
        return self._is_loaded

    def load(
        self,
        model_path: str = None,
        scaler_path: str = None,
        model_version: str = None,
    ) -> None:
        """
        Model ve scaler'ı diskten yükler.

        Args:
            model_path: Model .pkl dosyası yolu
            scaler_path: Scaler .pkl dosyası yolu
            model_version: Model versiyon etiketi
        """
        model_path = model_path or os.getenv("MODEL_PATH", "./models/best_model.pkl")
        scaler_path = scaler_path or os.getenv("SCALER_PATH", "./models/scaler.pkl")

        # Model yükle
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model dosyası bulunamadı: {model_path}\n"
                "Lütfen önce ML pipeline'ını çalıştırın: "
                "python -m src.training.run_pipeline"
            )

        logger.info(f"Model yükleniyor: {model_path}")
        self.model = joblib.load(model_path)
        logger.info(f"Model yüklendi: {type(self.model).__name__}")

        # Scaler yükle
        if os.path.exists(scaler_path):
            logger.info(f"Scaler yükleniyor: {scaler_path}")
            self.scaler = joblib.load(scaler_path)
            logger.info("Scaler yüklendi")
        else:
            logger.warning(f"Scaler bulunamadı: {scaler_path} — ölçekleme atlanacak")
            self.scaler = None

        # Versiyon
        self.model_version = model_version or f"{type(self.model).__name__}-v1.0"
        self._is_loaded = True

        logger.info(f"Model servisi hazır — versiyon: {self.model_version}")

    def predict(self, features: list[float]) -> dict:
        """
        Tek bir işlem için fraud tahmini yapar.

        Args:
            features: Feature array'i (V1..V28, Amount, time_of_day)
                      — TransactionInput.to_feature_array() çıktısı

        Returns:
            {
                "predicted_class": int,     # 0 veya 1
                "fraud_probability": float, # 0-1
                "is_fraud": bool,
                "model_version": str,
                "processing_time_ms": float,
            }
        """
        if not self._is_loaded:
            raise RuntimeError("Model henüz yüklenmedi! Önce load() çağırın.")

        start_time = time.perf_counter()

        # Feature array'i numpy'a dönüştür
        X = np.array(features).reshape(1, -1)

        # Scaler varsa Amount ve time_of_day kolonlarını ölçekle
        # Feature sırası: V1..V28 (indeks 0-27), Amount (28), time_of_day (29)
        if self.scaler is not None:
            # Amount (indeks 28) ve time_of_day (indeks 29) ölçeklenir
            scale_indices = [28, 29]
            X[:, scale_indices] = self.scaler.transform(
                X[:, scale_indices]
            )

        # Tahmin
        predicted_class = int(self.model.predict(X)[0])

        # Olasılık (destekliyorsa)
        fraud_probability = 0.0
        if hasattr(self.model, "predict_proba"):
            fraud_probability = float(self.model.predict_proba(X)[0][1])

        processing_time_ms = (time.perf_counter() - start_time) * 1000

        result = {
            "predicted_class": predicted_class,
            "fraud_probability": fraud_probability,
            "is_fraud": predicted_class == 1,
            "model_version": self.model_version,
            "processing_time_ms": round(processing_time_ms, 2),
        }

        logger.debug(
            f"Tahmin: class={predicted_class}, "
            f"prob={fraud_probability:.4f}, "
            f"süre={processing_time_ms:.2f}ms"
        )

        return result
