# Phase 4: FastAPI Prediction Service

**Tarih:** Nisan 2026  
**Durum:** ✅ Tamamlandı

---

## 1. Genel Bakış

Bu phase'de fraud detection sisteminin REST API katmanı oluşturuldu. FastAPI ile gerçek zamanlı tahmin, sağlık kontrolü ve istatistik endpoint'leri implementasyon edildi.

---

## 2. Oluşturulan Dosyalar

| Dosya | Açıklama |
|---|---|
| `src/api/main.py` | FastAPI app tanımı, lifespan, CORS, router binding |
| `src/api/dependencies.py` | Dependency injection (ModelService, DB session) |
| `src/api/schemas/transaction.py` | TransactionInput Pydantic modeli |
| `src/api/schemas/prediction.py` | PredictionResponse, HealthResponse, StatsResponse |
| `src/api/services/model_service.py` | Model yükleme ve tahmin servisi |
| `src/api/services/db_service.py` | DB yazma/okuma işlemleri |
| `src/api/routers/predict.py` | POST /predict endpoint |
| `src/api/routers/health.py` | GET /health, GET /stats endpoint'leri |

---

## 3. API Endpoint'leri

| Method | Path | Açıklama | Response |
|---|---|---|---|
| GET | `/` | API bilgisi | JSON |
| GET | `/health` | Model + DB sağlık kontrolü | HealthResponse |
| POST | `/predict` | Tek işlem fraud tahmini | PredictionResponse |
| GET | `/stats?minutes=60` | Tahmin istatistikleri | StatsResponse |
| GET | `/docs` | Swagger UI | HTML |
| GET | `/redoc` | ReDoc UI | HTML |

### POST /predict Akışı

```
Request → Pydantic Doğrulama → DB'ye Transaction Kaydet → Feature Array Oluştur
→ Scaler ile Ölçekle → Model Tahmin → DB'ye Prediction Kaydet → Response
```

---

## 4. Mimari Kararlar

### Model Service (Singleton Pattern)
- Model bir kez yüklenir (`lifespan` → `model_service.load()`)
- Tüm endpoint'lere `Depends(get_model_service)` ile inject edilir
- Model yüklenemezse API "degraded" modda çalışır (POST /predict → 503)

### Feature Ölçekleme
- Scaler, model servisi içinde `predict()` sırasında uygulanır
- Amount (indeks 28) ve time_of_day (indeks 29) ölçeklenir
- V1-V28 zaten PCA sonucu — ek ölçekleme gerekmez

### Error Handling
- Model yüklenmeden tahmin isteği → `503 Service Unavailable`
- Doğrulama hatası → `422 Unprocessable Entity` (Pydantic otomatik)
- İç hata → `500 Internal Server Error` + DB rollback

---

## 5. Çalıştırma

```bash
# Development
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Production
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Test İstekleri

```bash
# Sağlık kontrolü
curl http://localhost:8000/health

# Tahmin
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
    "actual_class": null
  }'

# İstatistikler (son 30 dakika)
curl http://localhost:8000/stats?minutes=30
```

---

## 6. Sonraki Adım

**Phase 5: Transaction Simulator** — API'ye otomatik işlem gönderen simulator oluşturulacak.
