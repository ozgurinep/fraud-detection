-- ============================================================
-- Fraud Detection System — PostgreSQL Şema Oluşturma
-- ============================================================
-- Bu script Docker Compose ile otomatik çalıştırılır
-- (docker-entrypoint-initdb.d/init.sql olarak mount edilir)
-- veya scripts/setup_db.sh ile manuel çalıştırılabilir.
-- ============================================================

-- UUID desteği
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ============================================================
-- 1. transactions tablosu
-- ============================================================
-- Her simüle edilen veya gerçek işlem bu tabloya yazılır.
CREATE TABLE IF NOT EXISTS transactions (
    id              SERIAL PRIMARY KEY,
    transaction_id  UUID NOT NULL UNIQUE DEFAULT gen_random_uuid(),
    created_at      TIMESTAMP WITH TIME ZONE DEFAULT NOW(),

    -- İşlem özellikleri (dataset feature'larına karşılık gelir)
    amount          NUMERIC(12, 2) NOT NULL,
    time_seconds    FLOAT NOT NULL,

    -- PCA bileşenleri (V1-V28)
    v1  FLOAT, v2  FLOAT, v3  FLOAT, v4  FLOAT,
    v5  FLOAT, v6  FLOAT, v7  FLOAT, v8  FLOAT,
    v9  FLOAT, v10 FLOAT, v11 FLOAT, v12 FLOAT,
    v13 FLOAT, v14 FLOAT, v15 FLOAT, v16 FLOAT,
    v17 FLOAT, v18 FLOAT, v19 FLOAT, v20 FLOAT,
    v21 FLOAT, v22 FLOAT, v23 FLOAT, v24 FLOAT,
    v25 FLOAT, v26 FLOAT, v27 FLOAT, v28 FLOAT,

    -- Gerçek etiket (simülatörde üretilir, biliniyorsa)
    actual_class    SMALLINT        -- 0: normal, 1: fraud, NULL: bilinmiyor
);

-- ============================================================
-- 2. predictions tablosu
-- ============================================================
-- Her API tahmin isteğinin çıktısı bu tabloya yazılır.
CREATE TABLE IF NOT EXISTS predictions (
    id                  SERIAL PRIMARY KEY,
    transaction_id      UUID NOT NULL REFERENCES transactions(transaction_id),
    predicted_at        TIMESTAMP WITH TIME ZONE DEFAULT NOW(),

    -- Model çıktıları
    predicted_class     SMALLINT NOT NULL,       -- 0: normal, 1: fraud
    fraud_probability   FLOAT NOT NULL,          -- Modelin fraud olasılığı tahmini
    model_version       VARCHAR(64),             -- MLflow run ID veya model versiyonu

    -- Performans metrikleri
    processing_time_ms  FLOAT,                   -- Tahmin süresi (milisaniye)

    -- Değerlendirme (gerçek etiket biliniyorsa hesaplanır)
    is_correct          BOOLEAN,                 -- predicted_class == actual_class
    is_false_positive   BOOLEAN,                 -- Fraud olmayan, fraud dendi
    is_false_negative   BOOLEAN                  -- Fraud olan, normal dendi
);

-- ============================================================
-- 3. model_metrics tablosu
-- ============================================================
-- Eğitim sırasında ve sonrasında hesaplanan metrikler loglanır.
CREATE TABLE IF NOT EXISTS model_metrics (
    id              SERIAL PRIMARY KEY,
    recorded_at     TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    model_name      VARCHAR(64) NOT NULL,
    model_version   VARCHAR(64),
    dataset_split   VARCHAR(16),                 -- train, test, validation

    -- Sınıflandırma metrikleri
    accuracy        FLOAT,
    precision_score FLOAT,
    recall_score    FLOAT,
    f1_score        FLOAT,
    roc_auc         FLOAT,
    avg_precision   FLOAT,                       -- Average Precision Score (PR AUC)

    -- Confusion matrix bileşenleri
    true_positives  INTEGER,
    true_negatives  INTEGER,
    false_positives INTEGER,
    false_negatives INTEGER,

    notes           TEXT
);

-- ============================================================
-- 4. system_logs tablosu
-- ============================================================
-- Simülatör hızı, API hataları gibi sistem olayları loglanır.
CREATE TABLE IF NOT EXISTS system_logs (
    id          SERIAL PRIMARY KEY,
    logged_at   TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    level       VARCHAR(16) NOT NULL,            -- INFO, WARNING, ERROR
    component   VARCHAR(64),                     -- api, simulator, dashboard
    message     TEXT NOT NULL
);

-- ============================================================
-- İndeksler
-- ============================================================
CREATE INDEX IF NOT EXISTS idx_transactions_created_at
    ON transactions(created_at DESC);

CREATE INDEX IF NOT EXISTS idx_transactions_transaction_id
    ON transactions(transaction_id);

CREATE INDEX IF NOT EXISTS idx_predictions_predicted_at
    ON predictions(predicted_at DESC);

CREATE INDEX IF NOT EXISTS idx_predictions_transaction_id
    ON predictions(transaction_id);

CREATE INDEX IF NOT EXISTS idx_predictions_class
    ON predictions(predicted_class);

CREATE INDEX IF NOT EXISTS idx_system_logs_logged_at
    ON system_logs(logged_at DESC);

CREATE INDEX IF NOT EXISTS idx_system_logs_level
    ON system_logs(level);

-- ============================================================
-- Tamamlandı
-- ============================================================
-- Tablolar: transactions, predictions, model_metrics, system_logs
-- İndeksler: 7 adet performans indeksi
