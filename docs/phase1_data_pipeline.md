# Phase 1: Project Setup & Data Pipeline

**Tarih:** Nisan 2026  
**Durum:** ✅ Tamamlandı

---

## 1. Genel Bakış

Bu phase'de projenin temel iskelet yapısı, bağımlılıklar, ortam değişkenleri ve veri işleme (preprocessing + SMOTE) pipeline'ı oluşturulmuştur.

---

## 2. Oluşturulan / Güncellenen Dosyalar

| Dosya | Açıklama |
|---|---|
| `requirements.txt` | Production Python bağımlılıkları (23 paket, pinlenmiş versiyonlar) |
| `requirements-dev.txt` | Dev bağımlılıkları (pytest, black, flake8, jupyter) — `requirements.txt`'yi inherit eder |
| `.env.example` | Ortam değişkenleri şablonu (PostgreSQL, FastAPI, Simulator, MLflow, Dashboard, Kaggle) |
| `.gitignore` | Kapsamlı ignore kuralları (data, models, mlruns, IDE, OS, Python) |
| `scripts/download_data.sh` | Kaggle CLI ile `creditcard.csv` indirme scripti (idempotent) |
| `src/__init__.py` | Root package init |
| `src/training/__init__.py` | Training package init |
| `src/training/preprocess.py` | Veri ön işleme modülü |
| `src/training/smote.py` | SMOTE oversampling modülü |

---

## 3. Preprocessing Pipeline (`src/training/preprocess.py`)

### Akış

```
creditcard.csv → load_raw_data() → engineer_features() → split_data() → scale_features() → save_processed_data()
```

### Fonksiyonlar

| Fonksiyon | Girdi | Çıktı | Açıklama |
|---|---|---|---|
| `load_raw_data()` | CSV yolu | DataFrame | Kaggle CSV'yi yükler, sınıf dağılımını loglar |
| `engineer_features()` | DataFrame | DataFrame | `Time → time_of_day` (mod 86400), `Time` düşürülür |
| `scale_features()` | DataFrame, scaler | (DataFrame, Scaler) | Amount + time_of_day → RobustScaler |
| `split_data()` | DataFrame | (train, test) | %80/%20, `stratify=y`, `random_state=42` |
| `save_processed_data()` | train, test | paths dict | CSV olarak `data/processed/` altına kayıt |
| `run_preprocessing()` | parametreler | results dict | Tüm pipeline'ı çalıştırır |

### Önemli Tasarım Kararları

- **RobustScaler** kullanıldı — fraud işlemlerindeki Amount outlier'larına karşı dayanıklı
- Scaler **yalnızca train set'e fit** edilir → test set'e sadece transform uygulanır (data leakage yok)
- Orijinal `Time` kolonu düşürülür, `time_of_day` (günün saniyesi) ile değiştirilir

---

## 4. SMOTE Pipeline (`src/training/smote.py`)

### Akış

```
data/processed/train.csv → apply_smote() → save_resampled_data() → data/processed/train_resampled.csv
```

### Fonksiyonlar

| Fonksiyon | Girdi | Çıktı | Açıklama |
|---|---|---|---|
| `apply_smote()` | train DataFrame | resampled DataFrame | SMOTE uygular, sentetik minority örnekleri üretir |
| `save_resampled_data()` | resampled DataFrame | dosya yolu | `train_resampled.csv` olarak kaydeder |
| `run_smote()` | parametreler | results dict | Tüm SMOTE pipeline'ını çalıştırır |

### Kritik Kural

> ⚠️ SMOTE yalnızca **train set** üzerine uygulanır.  
> Test seti asla SMOTE'a tabi tutulmaz — bu data leakage'a neden olur.

### Varsayılan Parametreler

- `sampling_strategy = "minority"` — minorite sınıf, majorite sınıf seviyesine çıkarılır
- `random_state = 42` — tekrarlanabilirlik

---

## 5. Çıktı Dosyaları

Pipeline çalıştırıldığında üretilen dosyalar:

```
data/processed/
├── train.csv              # SMOTE öncesi train set (%80)
├── train_resampled.csv    # SMOTE sonrası dengeli train set
└── test.csv               # Dokunulmamış test seti (%20)

models/
└── scaler.pkl             # RobustScaler (Amount + time_of_day)
```

---

## 6. Kullanım

```bash
# Ham veriyi indir
bash scripts/download_data.sh

# Preprocessing
python -m src.training.preprocess

# SMOTE
python -m src.training.smote
```

---

## 7. Sonraki Adım

**Phase 2: ML Model Training & Evaluation** — Bu phase'de oluşturulan `train_resampled.csv` ve `test.csv` dosyaları kullanılarak modeller eğitilecek ve MLflow'a loglanacak.
