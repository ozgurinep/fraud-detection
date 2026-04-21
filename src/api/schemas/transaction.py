"""
transaction.py — Transaction Input Pydantic Şeması
=====================================================
POST /predict endpoint'ine gelen istek gövdesi için doğrulama şeması.
"""

from pydantic import BaseModel, Field
from typing import Optional


class TransactionInput(BaseModel):
    """
    Tek bir kredi kartı işlemi için input şeması.

    Alanlar:
    - time_seconds: Dataset'teki Time kolonu (saniye cinsinden)
    - amount: İşlem tutarı
    - v1..v28: PCA bileşenleri
    - actual_class: Gerçek etiket (simülatörden, opsiyonel)
    """

    time_seconds: float = Field(..., description="İşlem zamanı (saniye)")
    amount: float = Field(..., ge=0, description="İşlem tutarı ($)")

    # PCA bileşenleri (V1-V28)
    v1: float = Field(0.0, description="PCA bileşeni V1")
    v2: float = Field(0.0, description="PCA bileşeni V2")
    v3: float = Field(0.0, description="PCA bileşeni V3")
    v4: float = Field(0.0, description="PCA bileşeni V4")
    v5: float = Field(0.0, description="PCA bileşeni V5")
    v6: float = Field(0.0, description="PCA bileşeni V6")
    v7: float = Field(0.0, description="PCA bileşeni V7")
    v8: float = Field(0.0, description="PCA bileşeni V8")
    v9: float = Field(0.0, description="PCA bileşeni V9")
    v10: float = Field(0.0, description="PCA bileşeni V10")
    v11: float = Field(0.0, description="PCA bileşeni V11")
    v12: float = Field(0.0, description="PCA bileşeni V12")
    v13: float = Field(0.0, description="PCA bileşeni V13")
    v14: float = Field(0.0, description="PCA bileşeni V14")
    v15: float = Field(0.0, description="PCA bileşeni V15")
    v16: float = Field(0.0, description="PCA bileşeni V16")
    v17: float = Field(0.0, description="PCA bileşeni V17")
    v18: float = Field(0.0, description="PCA bileşeni V18")
    v19: float = Field(0.0, description="PCA bileşeni V19")
    v20: float = Field(0.0, description="PCA bileşeni V20")
    v21: float = Field(0.0, description="PCA bileşeni V21")
    v22: float = Field(0.0, description="PCA bileşeni V22")
    v23: float = Field(0.0, description="PCA bileşeni V23")
    v24: float = Field(0.0, description="PCA bileşeni V24")
    v25: float = Field(0.0, description="PCA bileşeni V25")
    v26: float = Field(0.0, description="PCA bileşeni V26")
    v27: float = Field(0.0, description="PCA bileşeni V27")
    v28: float = Field(0.0, description="PCA bileşeni V28")

    # Gerçek etiket (simülatörden gelir, opsiyonel)
    actual_class: Optional[int] = Field(
        None,
        ge=0,
        le=1,
        description="Gerçek etiket: 0=normal, 1=fraud, null=bilinmiyor"
    )

    def to_feature_array(self) -> list[float]:
        """
        Model tahmini için feature array'i döndürür.
        Sıralama: V1..V28, Amount, time_of_day
        (preprocess.py'deki sıralamaya uygun)
        """
        return [
            self.v1, self.v2, self.v3, self.v4,
            self.v5, self.v6, self.v7, self.v8,
            self.v9, self.v10, self.v11, self.v12,
            self.v13, self.v14, self.v15, self.v16,
            self.v17, self.v18, self.v19, self.v20,
            self.v21, self.v22, self.v23, self.v24,
            self.v25, self.v26, self.v27, self.v28,
            self.amount,
            self.time_seconds % 86400,  # time_of_day dönüşümü
        ]

    def to_db_dict(self) -> dict:
        """Transaction ORM modeli için dict döndürür."""
        return {
            "amount": self.amount,
            "time_seconds": self.time_seconds,
            **{f"v{i}": getattr(self, f"v{i}") for i in range(1, 29)},
            "actual_class": self.actual_class,
        }

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "time_seconds": 52000.0,
                    "amount": 149.62,
                    "v1": -1.3598, "v2": -0.0728, "v3": 2.5363,
                    "v4": 1.3782, "v5": -0.3383, "v6": 0.4624,
                    "v7": 0.2396, "v8": 0.0987, "v9": 0.3638,
                    "v10": 0.0908, "v11": -0.5516, "v12": -0.6178,
                    "v13": -0.9914, "v14": -0.3112, "v15": 1.4682,
                    "v16": -0.4704, "v17": 0.2080, "v18": 0.0258,
                    "v19": 0.4040, "v20": 0.2514, "v21": -0.0183,
                    "v22": 0.2778, "v23": -0.1105, "v24": 0.0669,
                    "v25": 0.1285, "v26": -0.1891, "v27": 0.1336,
                    "v28": -0.0211,
                    "actual_class": None
                }
            ]
        }
    }
