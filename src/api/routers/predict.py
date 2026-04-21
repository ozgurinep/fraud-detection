"""
predict.py — POST /predict Endpoint
=======================================
Tek bir işlem için fraud tahmini yapar.
Transaction ve prediction'ı veritabanına kaydeder.
"""

import logging
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from src.database.connection import get_db
from src.api.dependencies import get_model_service
from src.api.services.model_service import ModelService
from src.api.services.db_service import save_transaction, save_prediction
from src.api.schemas.transaction import TransactionInput
from src.api.schemas.prediction import PredictionResponse

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Fraud tahmini",
    description="Tek bir kredi kartı işlemi için fraud tahmini yapar. "
                "İşlem ve tahmin sonucu veritabanına loglanır.",
    tags=["Prediction"],
)
async def predict(
    transaction: TransactionInput,
    model_svc: ModelService = Depends(get_model_service),
    db: Session = Depends(get_db),
):
    """
    Fraud tahmin endpoint'i.

    1. Transaction'ı veritabanına kaydet
    2. Feature array oluştur
    3. Model ile tahmin yap
    4. Tahmin sonucunu veritabanına kaydet
    5. Response döndür
    """
    # Model yüklü mü kontrol
    if not model_svc.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model henüz yüklenmedi. Lütfen bekleyin.",
        )

    try:
        # 1. Transaction'ı DB'ye kaydet
        txn = save_transaction(db, transaction)

        # 2. Feature array oluştur
        features = transaction.to_feature_array()

        # 3. Tahmin yap
        prediction_result = model_svc.predict(features)

        # 4. Tahmin sonucunu DB'ye kaydet
        save_prediction(db, txn, prediction_result)

        # 5. Response
        return PredictionResponse(
            transaction_id=str(txn.transaction_id),
            predicted_class=prediction_result["predicted_class"],
            fraud_probability=prediction_result["fraud_probability"],
            is_fraud=prediction_result["is_fraud"],
            model_version=prediction_result["model_version"],
            processing_time_ms=prediction_result["processing_time_ms"],
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Tahmin hatası: {e}", exc_info=True)
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Tahmin sırasında hata oluştu: {str(e)}",
        )
