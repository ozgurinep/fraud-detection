# Phase 3: PostgreSQL Database Layer

**Tarih:** Nisan 2026  
**Durum:** ✅ Tamamlandı

---

## 1. Genel Bakış

Bu phase'de fraud detection sisteminin veri saklama katmanı oluşturuldu. PostgreSQL veritabanı şeması, SQLAlchemy ORM modelleri ve bağlantı yönetimi implementasyonu tamamlandı.

---

## 2. Oluşturulan Dosyalar

| Dosya | Açıklama |
|---|---|
| `src/database/migrations/init_schema.sql` | SQL şema oluşturma (4 tablo + 7 indeks) |
| `src/database/connection.py` | SQLAlchemy engine, session factory, bağlantı yönetimi |
| `src/database/models.py` | ORM tablo modelleri (Transaction, Prediction, ModelMetric, SystemLog) |
| `src/database/__init__.py` | Package init — tüm public API export |
| `scripts/setup_db.sh` | Veritabanı oluşturma ve şema uygulama scripti |

---

## 3. Veritabanı Şeması

### Tablolar

| Tablo | Kolon Sayısı | Açıklama |
|---|---|---|
| `transactions` | 33 | Simüle edilen ve gerçek kredi kartı işlemleri |
| `predictions` | 10 | Model tahmin sonuçları |
| `model_metrics` | 17 | Model eğitim/değerlendirme metrikleri |
| `system_logs` | 5 | Sistem olayları (API hataları, simulator bilgileri) |

### İlişkiler

```
transactions.transaction_id (UUID) ←──── predictions.transaction_id (FK)
```

### İndeksler (7 adet)

| İndeks | Tablo | Kolon | Tür |
|---|---|---|---|
| `idx_transactions_created_at` | transactions | created_at DESC | Zaman bazlı sorgular |
| `idx_transactions_transaction_id` | transactions | transaction_id | FK join |
| `idx_predictions_predicted_at` | predictions | predicted_at DESC | Dashboard zaman sorguları |
| `idx_predictions_transaction_id` | predictions | transaction_id | FK join |
| `idx_predictions_class` | predictions | predicted_class | Fraud filtreleme |
| `idx_system_logs_logged_at` | system_logs | logged_at DESC | Log zaman sorguları |
| `idx_system_logs_level` | system_logs | level | Log seviye filtreleme |

---

## 4. SQLAlchemy Bağlantı Yönetimi (`connection.py`)

### Connection Pool Ayarları

| Parametre | Değer | Açıklama |
|---|---|---|
| `pool_size` | 10 | Havuzdaki sabit bağlantı sayısı |
| `max_overflow` | 20 | Yoğunlukta ek bağlantı limiti |
| `pool_pre_ping` | True | Bağlantı kesilmişse otomatik yenileme |
| `pool_recycle` | 3600 | 1 saatte bağlantıları yenileme |

### Kullanım Örnekleri

```python
# FastAPI dependency injection
from src.database.connection import get_db

@app.get("/example")
def example(db: Session = Depends(get_db)):
    ...

# Doğrudan kullanım
from src.database import check_connection, create_tables
check_connection()  # True/False
create_tables()     # ORM'den tablo oluştur
```

---

## 5. ORM Modelleri (`models.py`)

### Transaction Model
- UUID primary key (`gen_random_uuid()`)
- V1-V28 PCA bileşenleri (Float)
- `get_feature_dict()` utility metodu — API/model için feature dict döndürür
- `predictions` ilişkisi (one-to-many)

### Prediction Model
- Transaction'a FK referans (UUID)
- `is_correct`, `is_false_positive`, `is_false_negative` değerlendirme alanları
- `processing_time_ms` — tahmin performans ölçümü

### ModelMetric & SystemLog
- Eğitim metrikleri loglama (confusion matrix bileşenleri dahil)
- Sistem olayları (level + component bazlı filtreleme)

---

## 6. Kurulum

```bash
# Docker ile (önerilen)
docker-compose up -d postgres

# Manuel
bash scripts/setup_db.sh
```

---

## 7. Sonraki Adım

**Phase 4: FastAPI Prediction Service** — Veritabanı katmanını kullanarak REST API endpoint'leri oluşturulacak.
