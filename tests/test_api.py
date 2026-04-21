"""
test_api.py — FastAPI Endpoint Testleri
==========================================
FastAPI TestClient ile API endpoint'lerini test eder.
Veritabanı ve model bağımlılıklarını mock'lar.
"""

import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.dependencies import get_model_service
from src.database.connection import get_db


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def mock_model_service():
    """Mock model service — gerçek model yüklemeye gerek yok."""
    mock_svc = MagicMock()
    mock_svc.is_loaded = True
    mock_svc.model_version = "test-model-v1.0"
    mock_svc.predict.return_value = {
        "predicted_class": 0,
        "fraud_probability": 0.0523,
        "is_fraud": False,
        "model_version": "test-model-v1.0",
        "processing_time_ms": 5.42,
    }
    return mock_svc


@pytest.fixture
def mock_db_session():
    """Mock DB session."""
    mock_db = MagicMock()

    # flush — transaction_id üretmesi için
    def mock_add(obj):
        import uuid
        if not hasattr(obj, 'transaction_id') or obj.transaction_id is None:
            obj.transaction_id = uuid.uuid4()

    mock_db.add.side_effect = mock_add
    mock_db.flush.return_value = None
    mock_db.commit.return_value = None
    mock_db.refresh.return_value = None
    mock_db.rollback.return_value = None
    mock_db.close.return_value = None

    return mock_db


@pytest.fixture
def client(mock_model_service, mock_db_session):
    """Test client with mocked dependencies."""

    def override_model_service():
        return mock_model_service

    def override_db():
        yield mock_db_session

    app.dependency_overrides[get_model_service] = override_model_service
    app.dependency_overrides[get_db] = override_db

    with TestClient(app) as c:
        yield c

    app.dependency_overrides.clear()


# ============================================================
# Testler — Root
# ============================================================

class TestRootEndpoint:
    """GET / endpoint testleri."""

    def test_root_returns_200(self, client):
        response = client.get("/")
        assert response.status_code == 200

    def test_root_returns_service_info(self, client):
        response = client.get("/")
        data = response.json()
        assert "service" in data
        assert "version" in data
        assert data["docs"] == "/docs"


# ============================================================
# Testler — Health
# ============================================================

class TestHealthEndpoint:
    """GET /health endpoint testleri."""

    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_shows_model_loaded(self, client):
        response = client.get("/health")
        data = response.json()
        assert data["model_loaded"] is True
        assert data["model_version"] == "test-model-v1.0"

    def test_health_status_field(self, client):
        response = client.get("/health")
        data = response.json()
        assert "status" in data


# ============================================================
# Testler — Predict
# ============================================================

class TestPredictEndpoint:
    """POST /predict endpoint testleri."""

    @pytest.fixture
    def valid_transaction(self):
        """Geçerli bir transaction input."""
        return {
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
            "actual_class": None,
        }

    def test_predict_returns_200(self, client, valid_transaction):
        response = client.post("/predict", json=valid_transaction)
        assert response.status_code == 200

    def test_predict_returns_required_fields(self, client, valid_transaction):
        response = client.post("/predict", json=valid_transaction)
        data = response.json()
        assert "transaction_id" in data
        assert "predicted_class" in data
        assert "fraud_probability" in data
        assert "is_fraud" in data
        assert "model_version" in data
        assert "processing_time_ms" in data

    def test_predict_class_is_valid(self, client, valid_transaction):
        response = client.post("/predict", json=valid_transaction)
        data = response.json()
        assert data["predicted_class"] in [0, 1]

    def test_predict_probability_range(self, client, valid_transaction):
        response = client.post("/predict", json=valid_transaction)
        data = response.json()
        assert 0.0 <= data["fraud_probability"] <= 1.0

    def test_predict_is_fraud_matches_class(self, client, valid_transaction):
        response = client.post("/predict", json=valid_transaction)
        data = response.json()
        assert data["is_fraud"] == (data["predicted_class"] == 1)

    def test_predict_with_actual_class(self, client, valid_transaction):
        valid_transaction["actual_class"] = 0
        response = client.post("/predict", json=valid_transaction)
        assert response.status_code == 200

    def test_predict_invalid_amount_rejected(self, client, valid_transaction):
        valid_transaction["amount"] = -100.0
        response = client.post("/predict", json=valid_transaction)
        assert response.status_code == 422

    def test_predict_missing_required_field(self, client):
        response = client.post("/predict", json={"amount": 100.0})
        assert response.status_code == 422

    def test_predict_model_not_loaded(self, client, mock_model_service, valid_transaction):
        mock_model_service.is_loaded = False
        response = client.post("/predict", json=valid_transaction)
        assert response.status_code == 503


# ============================================================
# Testler — Docs
# ============================================================

class TestDocsEndpoint:
    """Swagger/ReDoc endpoint testleri."""

    def test_swagger_docs_available(self, client):
        response = client.get("/docs")
        assert response.status_code == 200

    def test_redoc_available(self, client):
        response = client.get("/redoc")
        assert response.status_code == 200
