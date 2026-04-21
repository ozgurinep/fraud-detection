"""
test_model_service.py — Model Service Testleri
==================================================
ModelService sınıfının birim testleri.
Gerçek model dosyası olmadan mock ile test eder.
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from src.api.services.model_service import ModelService


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def model_service():
    """Boş ModelService instance."""
    return ModelService()


@pytest.fixture
def loaded_model_service():
    """Mock model yüklenmiş ModelService."""
    svc = ModelService()

    # Mock model
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0])
    mock_model.predict_proba.return_value = np.array([[0.95, 0.05]])

    # Mock scaler
    mock_scaler = MagicMock()
    mock_scaler.transform.return_value = np.array([[88.29, 52000.0]])

    svc.model = mock_model
    svc.scaler = mock_scaler
    svc.model_version = "test-xgboost-v1.0"
    svc._is_loaded = True

    return svc


# ============================================================
# Testler — Initialization
# ============================================================

class TestModelServiceInit:
    """İlk durum testleri."""

    def test_initial_state_not_loaded(self, model_service):
        assert model_service.is_loaded is False

    def test_initial_model_is_none(self, model_service):
        assert model_service.model is None

    def test_initial_scaler_is_none(self, model_service):
        assert model_service.scaler is None

    def test_initial_version_unknown(self, model_service):
        assert model_service.model_version == "unknown"


# ============================================================
# Testler — Load
# ============================================================

class TestModelServiceLoad:
    """Model yükleme testleri."""

    def test_load_raises_on_missing_file(self, model_service):
        with pytest.raises(FileNotFoundError):
            model_service.load(
                model_path="nonexistent/model.pkl",
                scaler_path="nonexistent/scaler.pkl",
            )

    @patch("src.api.services.model_service.joblib")
    @patch("os.path.exists", return_value=True)
    def test_load_sets_loaded_flag(self, mock_exists, mock_joblib, model_service):
        mock_joblib.load.return_value = MagicMock()
        model_service.load(
            model_path="models/test.pkl",
            scaler_path="models/scaler.pkl",
        )
        assert model_service.is_loaded is True

    @patch("src.api.services.model_service.joblib")
    @patch("os.path.exists", return_value=True)
    def test_load_sets_model_version(self, mock_exists, mock_joblib, model_service):
        mock_joblib.load.return_value = MagicMock()
        model_service.load(
            model_path="models/test.pkl",
            scaler_path="models/scaler.pkl",
            model_version="custom-v2.0",
        )
        assert model_service.model_version == "custom-v2.0"


# ============================================================
# Testler — Predict
# ============================================================

class TestModelServicePredict:
    """Tahmin testleri."""

    def test_predict_raises_when_not_loaded(self, model_service):
        with pytest.raises(RuntimeError, match="yüklenmedi"):
            model_service.predict([0.0] * 30)

    def test_predict_returns_dict(self, loaded_model_service):
        result = loaded_model_service.predict([0.0] * 30)
        assert isinstance(result, dict)

    def test_predict_has_required_keys(self, loaded_model_service):
        result = loaded_model_service.predict([0.0] * 30)
        required_keys = [
            "predicted_class", "fraud_probability",
            "is_fraud", "model_version", "processing_time_ms",
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"

    def test_predict_class_is_int(self, loaded_model_service):
        result = loaded_model_service.predict([0.0] * 30)
        assert isinstance(result["predicted_class"], int)

    def test_predict_probability_is_float(self, loaded_model_service):
        result = loaded_model_service.predict([0.0] * 30)
        assert isinstance(result["fraud_probability"], float)

    def test_predict_processing_time_positive(self, loaded_model_service):
        result = loaded_model_service.predict([0.0] * 30)
        assert result["processing_time_ms"] >= 0

    def test_predict_is_fraud_bool(self, loaded_model_service):
        result = loaded_model_service.predict([0.0] * 30)
        assert isinstance(result["is_fraud"], bool)

    def test_predict_model_version_matches(self, loaded_model_service):
        result = loaded_model_service.predict([0.0] * 30)
        assert result["model_version"] == "test-xgboost-v1.0"

    def test_predict_fraud_case(self, loaded_model_service):
        loaded_model_service.model.predict.return_value = np.array([1])
        loaded_model_service.model.predict_proba.return_value = np.array([[0.1, 0.9]])

        result = loaded_model_service.predict([0.0] * 30)
        assert result["predicted_class"] == 1
        assert result["is_fraud"] is True
        assert result["fraud_probability"] == 0.9
