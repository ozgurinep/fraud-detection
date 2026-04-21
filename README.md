# 🛡️ AI-Powered Real-Time Credit Card Fraud Detection System

Kaggle Credit Card Fraud Detection dataset'i kullanılarak eğitilmiş ML modelleriyle gerçek zamanlı fraud tespiti yapan, izlenebilir ve servis edilebilir bir sistem.

---

## 🏗️ Sistem Mimarisi

```
┌─────────────────────────────────────────────────────────────────┐
│                    FRAUD DETECTION SYSTEM                       │
│                                                                 │
│  ┌──────────────┐     ┌──────────────┐     ┌────────────────┐  │
│  │  Transaction │────▶│  FastAPI     │────▶│  ML Model      │  │
│  │  Simulator   │     │  API :8000   │     │  (XGBoost)     │  │
│  └──────────────┘     └──────┬───────┘     └────────────────┘  │
│                              │                                  │
│                              ▼                                  │
│                    ┌─────────────────┐                          │
│                    │   PostgreSQL    │                          │
│                    │   :5432        │                          │
│                    └────────┬────────┘                          │
│                             │                                   │
│                             ▼                                   │
│                    ┌─────────────────┐    ┌──────────────────┐  │
│                    │   Streamlit     │    │   MLflow         │  │
│                    │   Dashboard    │    │   :5000          │  │
│                    │   :8501        │    └──────────────────┘  │
│                    └─────────────────┘                          │
└─────────────────────────────────────────────────────────────────┘
```

---

## ✨ Özellikler

- 🧠 **4 ML Model** — Logistic Regression, Random Forest, XGBoost, LightGBM
- ⚡ **Gerçek Zamanlı Tahmin** — FastAPI REST API ile < 100ms yanıt
- 🎲 **Transaction Simulator** — İstatistik tabanlı sentetik işlem üretici
- 📊 **Canlı Dashboard** — Streamlit ile fraud monitoring
- 🧪 **MLflow Entegrasyonu** — Model versiyonlama ve metrik takibi
- 🐳 **Docker Compose** — Tek komutla 5 servis
- 📈 **SMOTE** — İmbalanced dataset çözümü

---

## 🚀 Hızlı Başlangıç

### Ön Koşullar

- Python 3.11+
- Docker & Docker Compose
- Kaggle API token (~/.kaggle/kaggle.json)

### 1. Ortam Kurulumu

```bash
# Repoyu klonla
git clone <repo-url>
cd fraud-detection

# .env dosyası oluştur
cp .env.example .env
# .env dosyasını düzenleyip şifreleri güncelleyin

# Virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements-dev.txt
```

### 2. Veriyi İndir

```bash
bash scripts/download_data.sh
```

### 3. ML Pipeline Çalıştır

```bash
python -m src.training.run_pipeline
```

Bu komut sırasıyla:
1. Veriyi yükler ve ön işler (preprocessing)
2. SMOTE uygular (train set'e)
3. 4 modeli eğitir ve MLflow'a loglar
4. En iyi modeli `models/best_model.pkl` olarak kaydeder

### 4. Docker ile Tüm Sistemi Başlat

```bash
docker-compose up -d
```

### 5. Erişim

| Servis | URL |
|---|---|
| FastAPI Docs | http://localhost:8000/docs |
| Dashboard | http://localhost:8501 |
| MLflow UI | http://localhost:5000 |

---

## 📁 Proje Yapısı

```
fraud-detection/
├── data/
│   ├── raw/                    # Kaggle CSV (gitignore)
│   └── processed/              # İşlenmiş train/test CSV'ler
├── src/
│   ├── training/               # ML pipeline (preprocess, smote, train, evaluate)
│   ├── api/                    # FastAPI (routers, schemas, services)
│   ├── simulator/              # Transaction üretici ve sender
│   ├── monitoring/             # Dashboard sorguları ve alert'ler
│   └── database/               # SQLAlchemy ORM ve migrations
├── dashboard/
│   └── app.py                  # Streamlit dashboard
├── models/                     # Eğitilmiş model ve scaler (gitignore)
├── tests/                      # Pytest test suite
├── docker/                     # Dockerfile'lar
├── docs/                       # Phase dokümantasyonları
├── scripts/                    # Setup script'leri
├── docker-compose.yml
├── requirements.txt
└── requirements-dev.txt
```

---

## 🧪 Testler

```bash
# Tüm testleri çalıştır
pytest tests/ -v

# Belirli test dosyası
pytest tests/test_api.py -v
pytest tests/test_model_service.py -v
pytest tests/test_generator.py -v
```

---

## 📊 API Endpoint'leri

| Method | Path | Açıklama |
|---|---|---|
| GET | `/` | API bilgisi |
| GET | `/health` | Model + DB sağlık kontrolü |
| POST | `/predict` | Fraud tahmini |
| GET | `/stats?minutes=60` | Tahmin istatistikleri |
| GET | `/docs` | Swagger UI |

### Örnek Tahmin İsteği

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"time_seconds": 52000, "amount": 149.62, "v1": -1.36, "v2": -0.07, ...}'
```

---

## 🐳 Docker Servisleri

```bash
docker-compose up -d          # Başlat
docker-compose logs -f api    # API logları
docker-compose down           # Durdur
```

| Servis | Port | Açıklama |
|---|---|---|
| `postgres` | 5432 | PostgreSQL veritabanı |
| `api` | 8000 | FastAPI prediction servisi |
| `simulator` | — | Transaction üretici |
| `dashboard` | 8501 | Streamlit monitoring |
| `mlflow` | 5000 | MLflow tracking server |

---

## 📚 Dokümantasyon

| Doküman | İçerik |
|---|---|
| [Gereksinim Dokümanı](docs/fraud_detection_requirements.md) | Sistem gereksinimleri ve mimari |
| [Phase 1: Data Pipeline](docs/phase1_data_pipeline.md) | Preprocessing ve SMOTE |
| [Phase 2: ML Pipeline](docs/phase2_ml_pipeline.md) | Model eğitimi ve MLflow |
| [Phase 3: Database](docs/phase3_database.md) | PostgreSQL şeması ve ORM |
| [Phase 4: API Service](docs/phase4_api_service.md) | FastAPI endpoint'leri |
| [Phase 5: Simulator](docs/phase5_simulator.md) | Transaction üretici |
| [Phase 6: Dashboard](docs/phase6_dashboard.md) | Streamlit monitoring |
| [Phase 7: Deployment](docs/phase7_deployment.md) | Docker ve testler |

---

## 📝 Lisans

Bu proje eğitim amaçlı geliştirilmiştir.

---

**Versiyon:** 1.0.0  
**Tarih:** Nisan 2026
