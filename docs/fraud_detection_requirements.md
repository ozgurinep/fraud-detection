# AI Powered Real-Time Credit Card Fraud Detection System
## Requirements & Architecture Document

**Version:** 1.0  
**Tarih:** Nisan 2026  
**Durum:** Planlama aşaması

---

## İçindekiler

1. [Proje Özeti](#1-proje-özeti)
2. [Sistem Mimarisi](#2-sistem-mimarisi)
3. [Teknoloji Stack](#3-teknoloji-stack)
4. [Klasör ve Dosya Yapısı](#4-klasör-ve-dosya-yapısı)
5. [PostgreSQL Gereksinimleri](#5-postgresql-gereksinimleri)
6. [ML Pipeline Gereksinimleri](#6-ml-pipeline-gereksinimleri)
7. [API Gereksinimleri](#7-api-gereksinimleri)
8. [Transaction Simulator Gereksinimleri](#8-transaction-simulator-gereksinimleri)
9. [Monitoring & Dashboard Gereksinimleri](#9-monitoring--dashboard-gereksinimleri)
10. [Python Bağımlılıkları](#10-python-bağımlılıkları)
11. [Docker & Ortam Gereksinimleri](#11-docker--ortam-gereksinimleri)
12. [Geliştirme Sırası](#12-geliştirme-sırası)

---

## 1. Proje Özeti

### 1.1 Amaç

Kaggle Credit Card Fraud Detection dataset'i kullanılarak eğitilmiş bir makine öğrenmesi modelinin, simüle edilmiş gerçek zamanlı işlem akışı üzerinde anlık fraud tespiti yapmasını sağlayan, izlenebilir ve servis edilebilir bir sistem geliştirmek.

### 1.2 Kapsam

- Offline ML model eğitimi (SMOTE ile dengelenmiş veri üzerinde)
- REST API üzerinden gerçek zamanlı tahmin servisi
- İstatistik tabanlı transaction simülatörü
- PostgreSQL tabanlı işlem ve tahmin loglama
- Streamlit monitoring dashboard

### 1.3 Kapsam Dışı

- Gerçek banka/ödeme sistemi entegrasyonu
- Kullanıcı kimlik doğrulama sistemi
- Kafka / gerçek stream processing altyapısı
- Model otomatik yeniden eğitimi (retraining pipeline)

---

## 2. Sistem Mimarisi

```
┌─────────────────────────────────────────────────────────────────┐
│                        FRAUD DETECTION SYSTEM                   │
│                                                                 │
│  ┌──────────────┐     ┌──────────────┐     ┌────────────────┐  │
│  │  Transaction │────▶│  FastAPI     │────▶│  ML Model      │  │
│  │  Simulator   │     │  Serving     │     │  (XGBoost /    │  │
│  │              │     │  Layer       │     │   LightGBM)    │  │
│  └──────────────┘     └──────┬───────┘     └────────────────┘  │
│                              │                                  │
│                              ▼                                  │
│                    ┌─────────────────┐                          │
│                    │   PostgreSQL    │                          │
│                    │   Database      │                          │
│                    └────────┬────────┘                          │
│                             │                                   │
│                             ▼                                   │
│                    ┌─────────────────┐                          │
│                    │   Streamlit     │                          │
│                    │   Dashboard     │                          │
│                    └─────────────────┘                          │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                    ML PIPELINE                           │  │
│  │  Kaggle Data ──▶ EDA ──▶ SMOTE ──▶ Train ──▶ MLflow    │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### 2.1 Veri Akışı

```
1. Kaggle CSV
        │
        ▼
2. Preprocessing (scaling, cleaning)
        │
        ▼
3. Train / Test Split  (%80 / %20)
        │
        ├──── Train Set ──▶ SMOTE ──▶ Model Eğitimi ──▶ MLflow'a kayıt
        │
        └──── Test Set  ──▶ Değerlendirme (F1, Precision, Recall, AUC-ROC)
                                    │
                                    ▼
                            En iyi model seçimi
                                    │
                                    ▼
                         models/best_model.pkl olarak kaydedilir
                                    │
                                    ▼
                         FastAPI tarafından yüklenir
                                    │
                         (Simülatörden gelen her işlem için)
                                    ▼
                         Tahmin → PostgreSQL'e log → Dashboard
```

---

## 3. Teknoloji Stack

| Katman | Teknoloji | Versiyon | Açıklama |
|---|---|---|---|
| Dil | Python | 3.11+ | Ana geliştirme dili |
| ML - Baseline | Scikit-learn | 1.4+ | Logistic Regression, Random Forest |
| ML - Ana Model | XGBoost | 2.0+ | Gradient boosting, hız odaklı |
| ML - Alternatif | LightGBM | 4.0+ | Büyük veri için tercih |
| İmbalance | Imbalanced-learn | 0.11+ | SMOTE implementasyonu |
| Experiment Tracking | MLflow | 2.10+ | Model versiyonlama ve metrik takibi |
| API Framework | FastAPI | 0.110+ | Async REST API |
| API Server | Uvicorn | 0.27+ | ASGI server |
| Veri İşleme | Pandas | 2.1+ | Veri manipülasyonu |
| Sayısal İşlem | NumPy | 1.26+ | Array operasyonları |
| Veri Görselleştirme | Matplotlib / Seaborn | 3.8+ / 0.13+ | EDA grafikleri |
| Dashboard | Streamlit | 1.32+ | Monitoring arayüzü |
| Veritabanı | PostgreSQL | 15+ | İşlem ve tahmin loglama |
| ORM | SQLAlchemy | 2.0+ | DB etkileşimi |
| DB Driver | Psycopg2 | 2.9+ | PostgreSQL Python sürücüsü |
| Container | Docker + Docker Compose | Latest | Ortam yönetimi |
| Veri Doğrulama | Pydantic | 2.0+ | API input/output şemaları |
| HTTP Client | httpx | 0.27+ | Simülatörden API'ye istek |

---

## 4. Klasör ve Dosya Yapısı

```
fraud-detection/
│
├── data/
│   ├── raw/
│   │   └── creditcard.csv              # Kaggle'dan indirilen ham veri (git'e ekleme)
│   └── processed/
│       ├── train.csv                   # SMOTE öncesi train set
│       ├── train_resampled.csv         # SMOTE sonrası train set
│       └── test.csv                    # Dokunulmamış test seti
│
├── notebooks/
│   ├── 01_eda.ipynb                    # Keşifsel veri analizi
│   ├── 02_preprocessing.ipynb          # Veri temizleme, scaling
│   ├── 03_modeling.ipynb               # Model eğitimi ve karşılaştırma
│   └── 04_evaluation.ipynb             # Model değerlendirme, confusion matrix
│
├── src/
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── preprocess.py               # Veri temizleme, scaling fonksiyonları
│   │   ├── smote.py                    # SMOTE uygulama ve kayıt
│   │   ├── train.py                    # Model eğitim döngüsü (tüm algoritmalar)
│   │   ├── evaluate.py                 # Metrik hesaplama, raporlama
│   │   └── run_pipeline.py             # Tüm pipeline'ı çalıştıran entry point
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py                     # FastAPI app tanımı, lifespan
│   │   ├── routers/
│   │   │   ├── __init__.py
│   │   │   ├── predict.py              # POST /predict endpoint
│   │   │   └── health.py              # GET /health endpoint
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   ├── transaction.py          # TransactionInput Pydantic modeli
│   │   │   └── prediction.py           # PredictionResponse Pydantic modeli
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── model_service.py        # Model yükleme, tahmin yapma
│   │   │   └── db_service.py           # Tahmin sonuçlarını DB'ye yazma
│   │   └── dependencies.py             # FastAPI dependency injection
│   │
│   ├── simulator/
│   │   ├── __init__.py
│   │   ├── generator.py                # İstatistik tabanlı işlem üretici
│   │   ├── sender.py                   # API'ye HTTP isteği gönderici
│   │   └── run_simulator.py            # Simülatör entry point
│   │
│   ├── monitoring/
│   │   ├── __init__.py
│   │   ├── queries.py                  # Dashboard için DB sorguları
│   │   └── alerts.py                   # Eşik aşımı kontrolleri (opsiyonel)
│   │
│   └── database/
│       ├── __init__.py
│       ├── connection.py               # SQLAlchemy engine ve session
│       ├── models.py                   # ORM tablo tanımları
│       └── migrations/
│           └── init_schema.sql         # İlk şema oluşturma scripti
│
├── dashboard/
│   └── app.py                          # Streamlit dashboard uygulaması
│
├── models/
│   ├── .gitkeep
│   └── best_model.pkl                  # Eğitim sonrası kaydedilen model (git'e ekleme)
│
├── mlruns/                             # MLflow otomatik oluşturur (git'e ekleme)
│
├── tests/
│   ├── __init__.py
│   ├── test_api.py                     # API endpoint testleri
│   ├── test_model_service.py           # Model servis testleri
│   └── test_generator.py              # Simülatör testleri
│
├── scripts/
│   ├── setup_db.sh                     # DB oluşturma ve şema uygulama
│   └── download_data.sh               # Kaggle CLI ile veri indirme
│
├── docker/
│   ├── Dockerfile.api                  # FastAPI container
│   ├── Dockerfile.simulator            # Simülatör container
│   └── Dockerfile.dashboard            # Streamlit container
│
├── docker-compose.yml                  # Tüm servisleri ayağa kaldırır
├── .env.example                        # Ortam değişkenleri şablonu
├── .env                                # Gerçek değerler (git'e ekleme)
├── .gitignore
├── requirements.txt                    # Production bağımlılıkları
├── requirements-dev.txt                # Geliştirme bağımlılıkları (pytest, black vb.)
└── README.md
```

---

## 5. PostgreSQL Gereksinimleri

### 5.1 Veritabanı Bilgileri

| Parametre | Değer |
|---|---|
| Veritabanı adı | `fraud_detection` |
| Kullanıcı | `fraud_user` |
| Şifre | `.env` dosyasından okunur |
| Port | `5432` |
| Host | `localhost` (Docker: `postgres`) |

### 5.2 Tablolar

#### `transactions` tablosu

Her simüle edilen veya gerçek işlem bu tabloya yazılır.

```sql
CREATE TABLE transactions (
    id              SERIAL PRIMARY KEY,
    transaction_id  UUID NOT NULL DEFAULT gen_random_uuid(),
    created_at      TIMESTAMP WITH TIME ZONE DEFAULT NOW(),

    -- İşlem özellikleri (dataset feature'larına karşılık gelir)
    amount          NUMERIC(12, 2) NOT NULL,
    time_seconds    FLOAT NOT NULL,         -- Dataset'teki Time kolonu
    v1              FLOAT, v2  FLOAT, v3  FLOAT, v4  FLOAT,
    v5              FLOAT, v6  FLOAT, v7  FLOAT, v8  FLOAT,
    v9              FLOAT, v10 FLOAT, v11 FLOAT, v12 FLOAT,
    v13             FLOAT, v14 FLOAT, v15 FLOAT, v16 FLOAT,
    v17             FLOAT, v18 FLOAT, v19 FLOAT, v20 FLOAT,
    v21             FLOAT, v22 FLOAT, v23 FLOAT, v24 FLOAT,
    v25             FLOAT, v26 FLOAT, v27 FLOAT, v28 FLOAT,

    -- Gerçek etiket (simülatörde üretilir, biliniyorsa)
    actual_class    SMALLINT                -- 0: normal, 1: fraud, NULL: bilinmiyor
);
```

#### `predictions` tablosu

Her API tahmin isteğinin çıktısı bu tabloya yazılır.

```sql
CREATE TABLE predictions (
    id                  SERIAL PRIMARY KEY,
    transaction_id      UUID NOT NULL REFERENCES transactions(transaction_id),
    predicted_at        TIMESTAMP WITH TIME ZONE DEFAULT NOW(),

    -- Model çıktıları
    predicted_class     SMALLINT NOT NULL,  -- 0: normal, 1: fraud
    fraud_probability   FLOAT NOT NULL,     -- Modelin fraud olasılığı tahmini
    model_version       VARCHAR(64),        -- MLflow run ID veya model versiyonu

    -- Değerlendirme (gerçek etiket biliniyorsa hesaplanır)
    is_correct          BOOLEAN,            -- predicted_class == actual_class
    is_false_positive   BOOLEAN,            -- Fraud olmayan, fraud dendi
    is_false_negative   BOOLEAN             -- Fraud olan, normal dendi
);
```

#### `model_metrics` tablosu

Eğitim sırasında ve sonrasında hesaplanan metrikler loglanır.

```sql
CREATE TABLE model_metrics (
    id              SERIAL PRIMARY KEY,
    recorded_at     TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    model_name      VARCHAR(64) NOT NULL,   -- xgboost, lightgbm, random_forest vb.
    model_version   VARCHAR(64),
    dataset_split   VARCHAR(16),            -- train, test, validation

    -- Sınıflandırma metrikleri
    accuracy        FLOAT,
    precision_score FLOAT,
    recall_score    FLOAT,
    f1_score        FLOAT,
    roc_auc         FLOAT,
    avg_precision   FLOAT,                  -- Average Precision Score (PR AUC)

    -- Confusion matrix bileşenleri
    true_positives  INTEGER,
    true_negatives  INTEGER,
    false_positives INTEGER,
    false_negatives INTEGER,

    notes           TEXT
);
```

#### `system_logs` tablosu

Simülatör hızı, API hataları gibi sistem olayları loglanır.

```sql
CREATE TABLE system_logs (
    id          SERIAL PRIMARY KEY,
    logged_at   TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    level       VARCHAR(16) NOT NULL,   -- INFO, WARNING, ERROR
    component   VARCHAR(64),            -- api, simulator, dashboard
    message     TEXT NOT NULL
);
```

### 5.3 İndeksler

```sql
CREATE INDEX idx_transactions_created_at ON transactions(created_at DESC);
CREATE INDEX idx_predictions_predicted_at ON predictions(predicted_at DESC);
CREATE INDEX idx_predictions_transaction_id ON predictions(transaction_id);
CREATE INDEX idx_predictions_class ON predictions(predicted_class);
```

### 5.4 Ortam Değişkenleri

`.env.example` dosyasında şu değişkenler tanımlı olacak:

```env
# PostgreSQL
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=fraud_detection
POSTGRES_USER=fraud_user
POSTGRES_PASSWORD=your_secure_password

# FastAPI
API_HOST=0.0.0.0
API_PORT=8000
MODEL_PATH=./models/best_model.pkl
SCALER_PATH=./models/scaler.pkl

# Simulator
SIMULATOR_API_URL=http://localhost:8000
SIMULATOR_TRANSACTIONS_PER_SECOND=5
SIMULATOR_FRAUD_RATIO=0.002   # Simülatörün kaçta birini fraud üretmesi gerektiği

# MLflow
MLFLOW_TRACKING_URI=./mlruns

# Dashboard
DASHBOARD_REFRESH_INTERVAL=5  # saniye
```

---

## 6. ML Pipeline Gereksinimleri

### 6.1 Preprocessing (`src/training/preprocess.py`)

- `Time` kolonu günün saatine dönüştürülür: `time_of_day = Time % 86400`
- `Amount` kolonu `RobustScaler` ile ölçeklenir (outlier'lara dayanıklı)
- Train/test split: `%80 / %20`, `stratify=y` ile sınıf dengesi korunur
- `random_state=42` tüm rastgele işlemlerde sabit tutulur

### 6.2 SMOTE (`src/training/smote.py`)

- Yalnızca **train set** üzerine uygulanır — test seti kesinlikle dokunulmaz
- `SMOTE(random_state=42, sampling_strategy='minority')` kullanılır
- Uygulama öncesi ve sonrası sınıf dağılımı loglanır

### 6.3 Model Eğitimi (`src/training/train.py`)

Eğitilecek modeller ve temel parametreler:

| Model | Kütüphane | Notlar |
|---|---|---|
| Logistic Regression | scikit-learn | Baseline, yorumlanabilirlik için |
| Random Forest | scikit-learn | Ensemble baseline |
| XGBoost | xgboost | Ana aday; `scale_pos_weight` ayarlanır |
| LightGBM | lightgbm | XGBoost alternatifi; `is_unbalance=True` |

Her model için MLflow'a loglanacaklar:
- Tüm hiperparametreler
- F1 Score (macro), Precision, Recall, ROC-AUC, PR-AUC
- Confusion matrix (artifact olarak PNG)
- Eğitilmiş model (artifact olarak .pkl)

### 6.4 Model Seçimi

En iyi model **F1 Score** metriğine göre seçilir. Seçilen model `models/best_model.pkl`, kullanılan scaler ise `models/scaler.pkl` olarak kaydedilir.

### 6.5 Değerlendirme Metrikleri

Accuracy metriği **birincil metrik olarak kullanılmaz**. Öncelik sırası:

1. F1 Score (fraud sınıfı için)
2. Recall (fraud'u kaçırmamak kritik)
3. Precision (false positive sayısını kontrol etmek için)
4. ROC-AUC
5. PR-AUC (imbalanced dataset için ROC'tan daha anlamlı)

---

## 7. API Gereksinimleri

### 7.1 Endpoint Listesi

| Method | Path | Açıklama |
|---|---|---|
| GET | `/health` | API ve model sağlık kontrolü |
| POST | `/predict` | Tek işlem için fraud tahmini |
| GET | `/stats` | Son N dakikanın tahmin istatistikleri |

### 7.2 Request Şeması (`POST /predict`)

```json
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
  "actual_class": null
}
```

### 7.3 Response Şeması

```json
{
  "transaction_id": "550e8400-e29b-41d4-a716-446655440000",
  "predicted_class": 1,
  "fraud_probability": 0.9341,
  "is_fraud": true,
  "model_version": "xgboost-v1.2",
  "processing_time_ms": 12.4
}
```

### 7.4 Performans Gereksinimleri

- Tek tahmin yanıt süresi: **< 100ms** (p95)
- Eş zamanlı istek kapasitesi: en az 10 req/s

---

## 8. Transaction Simulator Gereksinimleri

### 8.1 Genel Davranış

- Dataset istatistiklerinden (mean, std) `numpy.random.normal` ile yeni işlemler üretir
- Her N saniyede bir `POST /predict` isteği gönderir (N, `.env` ile ayarlanır)
- Üretilen işlemlerin `SIMULATOR_FRAUD_RATIO` kadarı fraud olarak etiketlenir
- Sonsuz döngüde çalışır, `CTRL+C` ile durdurulur
- Her gönderilen işlem ve alınan cevap konsola loglanır

### 8.2 Fraud İşlem Üretimi

Fraud işlemler için özellikle şu koşullar uygulanır:

- `Amount` genelde ya çok küçük (test amaçlı) ya da çok büyük üretilir
- V-feature'ları fraud sınıfının istatistiksel dağılımından örneklenir

### 8.3 Çıktı Formatı (Konsol)

```
[2026-04-21 14:32:01] TXN-550e8400 | Amount: $149.62 | Prediction: FRAUD (93.4%) | ✗ Yanlış (Actual: Normal)
[2026-04-21 14:32:02] TXN-a1b2c3d4 | Amount: $23.10  | Prediction: Normal (2.1%) | ✓ Doğru
```

---

## 9. Monitoring & Dashboard Gereksinimleri

### 9.1 Dashboard Bölümleri (`dashboard/app.py`)

**Özet Kartları (otomatik yenilenir)**
- Toplam işlem sayısı (son 1 saat)
- Tespit edilen fraud sayısı
- Fraud oranı (%)
- Ortalama fraud olasılığı

**Zaman Serisi Grafiği**
- Son 30 dakikada dakika bazında işlem ve fraud sayısı
- X ekseni: zaman, Y ekseni: sayı

**Confusion Matrix**
- Gerçek etiket bilinen işlemler için anlık confusion matrix

**Son İşlemler Tablosu**
- Son 50 işlem: zaman, tutar, tahmin, olasılık, durum

**Model Bilgisi**
- Kullanılan model adı ve versiyonu
- Eğitim metrikleri (F1, AUC)

### 9.2 Yenileme

Dashboard `DASHBOARD_REFRESH_INTERVAL` saniyede bir otomatik yenilenir (`st.rerun()`).

---

## 10. Python Bağımlılıkları

### `requirements.txt`

```
fastapi==0.110.0
uvicorn[standard]==0.27.0
pydantic==2.6.0
sqlalchemy==2.0.28
psycopg2-binary==2.9.9
pandas==2.1.4
numpy==1.26.4
scikit-learn==1.4.1
imbalanced-learn==0.11.0
xgboost==2.0.3
lightgbm==4.3.0
mlflow==2.11.0
joblib==1.3.2
python-dotenv==1.0.1
httpx==0.27.0
streamlit==1.32.0
matplotlib==3.8.3
seaborn==0.13.2
```

### `requirements-dev.txt`

```
pytest==8.1.0
pytest-asyncio==0.23.5
httpx==0.27.0        # API test client
black==24.2.0        # Code formatter
flake8==7.0.0        # Linter
jupyter==1.0.0       # Notebook desteği
ipykernel==6.29.3
```

---

## 11. Docker & Ortam Gereksinimleri

### 11.1 `docker-compose.yml` Servisleri

```yaml
services:

  postgres:
    image: postgres:15
    environment:
      POSTGRES_DB: fraud_detection
      POSTGRES_USER: fraud_user
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data
      - ./src/database/migrations/init_schema.sql:/docker-entrypoint-initdb.d/init.sql

  api:
    build:
      context: .
      dockerfile: docker/Dockerfile.api
    ports:
      - "8000:8000"
    depends_on:
      - postgres
    env_file:
      - .env
    volumes:
      - ./models:/app/models

  simulator:
    build:
      context: .
      dockerfile: docker/Dockerfile.simulator
    depends_on:
      - api
    env_file:
      - .env

  dashboard:
    build:
      context: .
      dockerfile: docker/Dockerfile.dashboard
    ports:
      - "8501:8501"
    depends_on:
      - postgres
    env_file:
      - .env

  mlflow:
    image: python:3.11-slim
    command: >
      bash -c "pip install mlflow && mlflow server
      --host 0.0.0.0 --port 5000
      --backend-store-uri sqlite:///mlflow.db
      --default-artifact-root ./mlruns"
    ports:
      - "5000:5000"
    volumes:
      - ./mlruns:/mlruns

volumes:
  postgres_data:
```

### 11.2 `.gitignore` Eklemeleri

```
data/raw/
data/processed/
models/*.pkl
mlruns/
.env
__pycache__/
*.pyc
.pytest_cache/
```

---

## 12. Geliştirme Sırası

Önerilen geliştirme sırası ve her adımın bağımlılıkları:

| Adım | Bileşen | Çıktı | Bağımlılık |
|---|---|---|---|
| 1 | EDA Notebook | Veri anlayışı, feature önem analizi | Ham dataset |
| 2 | Preprocessing | `train.csv`, `test.csv`, `scaler.pkl` | Adım 1 |
| 3 | SMOTE + Model Eğitimi | `best_model.pkl`, MLflow kayıtları | Adım 2 |
| 4 | PostgreSQL Şeması | Tablolar ve indeksler | — |
| 5 | FastAPI — predict endpoint | Çalışan `/predict` | Adım 3, 4 |
| 6 | Transaction Simulator | Gerçek zamanlı istek akışı | Adım 5 |
| 7 | Streamlit Dashboard | Canlı monitoring ekranı | Adım 4, 5, 6 |
| 8 | Docker Compose | Tek komutla çalışan sistem | Adım 1–7 |
| 9 | Testler | `pytest` test suite | Adım 5, 6 |

---

*Bu doküman, geliştirme sürecinde referans alınacak yaşayan bir belgedir. Proje ilerledikçe güncellenmelidir.*
