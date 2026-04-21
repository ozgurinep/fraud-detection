# Phase 2: ML Model Training & Evaluation

**Tarih:** Nisan 2026  
**Durum:** ✅ Tamamlandı

---

## 1. Genel Bakış

Bu phase'de 4 farklı ML modeli eğitilir, MLflow'a loglanır ve F1 Score'a göre en iyi model seçilerek `models/best_model.pkl` olarak kaydedilir.

---

## 2. Oluşturulan Dosyalar

| Dosya | Açıklama |
|---|---|
| `src/training/evaluate.py` | Model değerlendirme — metrikler, grafikler, classification report |
| `src/training/train.py` | Model eğitimi — 4 model, MLflow entegrasyonu, en iyi model seçimi |
| `src/training/run_pipeline.py` | Tüm pipeline entry point — CLI argümanları destekler |

---

## 3. Eğitilen Modeller

| Model | Kütüphane | Rolü | Önemli Parametreler |
|---|---|---|---|
| Logistic Regression | scikit-learn | Baseline, yorumlanabilirlik | `max_iter=1000, solver=lbfgs` |
| Random Forest | scikit-learn | Ensemble baseline | `n_estimators=200, max_depth=15` |
| XGBoost | xgboost | Ana aday | `n_estimators=300, max_depth=6, lr=0.1` |
| LightGBM | lightgbm | Alternatif | `n_estimators=300, max_depth=6, lr=0.1` |

> **Not:** `scale_pos_weight` ve `is_unbalance` parametreleri 1/False olarak ayarlandı çünkü SMOTE sonrası veri zaten dengelenmiştir.

---

## 4. Değerlendirme Metrikleri (`evaluate.py`)

### Metrik Öncelik Sırası

| Sıra | Metrik | Neden |
|---|---|---|
| 1 | **F1 Score** | Precision-Recall dengesi, model seçim kriteri |
| 2 | **Recall** | Fraud'u kaçırmamak kritik |
| 3 | **Precision** | False positive'leri kontrol etmek |
| 4 | **ROC-AUC** | Genel sınıflandırma gücü |
| 5 | **PR-AUC** | İmbalanced dataset için ROC'tan daha anlamlı |

> ⚠️ **Accuracy birincil metrik olarak kullanılmaz** — %99.8 normal olan veri setinde her şeyi "normal" tahmin eden model %99.8 accuracy alır.

### Üretilen Grafikler

Her model için `models/plots/` altına:
- `{model}_confusion_matrix.png` — Confusion matrix heatmap
- `{model}_roc_curve.png` — ROC eğrisi (AUC değeri ile)
- `{model}_pr_curve.png` — Precision-Recall eğrisi (AP değeri ile)

---

## 5. MLflow Entegrasyonu (`train.py`)

Her model eğitimi sırasında MLflow'a loglanan bilgiler:

| Kategori | İçerik |
|---|---|
| **Parameters** | Tüm hiperparametreler + model_type |
| **Metrics** | F1, Precision, Recall, Accuracy, ROC-AUC, PR-AUC, TP, FP, FN, TN, training_time |
| **Artifacts** | Model dosyası (.pkl), confusion matrix, ROC curve, PR curve PNG'leri |

### MLflow UI Erişimi

```bash
mlflow ui --port 5000
# Tarayıcıda: http://localhost:5000
```

---

## 6. Pipeline Entry Point (`run_pipeline.py`)

### Tam Pipeline

```bash
python -m src.training.run_pipeline
```

### Adım Atlama (zaten işlenmiş veri varsa)

```bash
# Sadece model eğitimi
python -m src.training.run_pipeline --skip-preprocessing --skip-smote

# Sadece SMOTE + eğitim
python -m src.training.run_pipeline --skip-preprocessing
```

### CLI Argümanları

| Argüman | Varsayılan | Açıklama |
|---|---|---|
| `--raw-path` | `data/raw/creditcard.csv` | Ham veri yolu |
| `--output-dir` | `data/processed` | İşlenmiş veri çıktı klasörü |
| `--model-save-path` | `models/best_model.pkl` | En iyi model kayıt yolu |
| `--scaler-path` | `models/scaler.pkl` | Scaler kayıt yolu |
| `--mlflow-experiment` | `fraud-detection` | MLflow experiment adı |
| `--mlflow-tracking-uri` | `.env`'den | MLflow tracking URI |
| `--skip-preprocessing` | False | Preprocessing'i atla |
| `--skip-smote` | False | SMOTE'u atla |
| `--random-state` | 42 | Rastgelelik seed'i |

---

## 7. Çıktı Dosyaları

```
models/
├── best_model.pkl                        # En iyi model (F1'e göre)
├── scaler.pkl                            # RobustScaler (Phase 1'de oluşturulur)
└── plots/
    ├── LogisticRegression_confusion_matrix.png
    ├── LogisticRegression_roc_curve.png
    ├── LogisticRegression_pr_curve.png
    ├── RandomForest_confusion_matrix.png
    ├── RandomForest_roc_curve.png
    ├── RandomForest_pr_curve.png
    ├── XGBoost_confusion_matrix.png
    ├── XGBoost_roc_curve.png
    ├── XGBoost_pr_curve.png
    ├── LightGBM_confusion_matrix.png
    ├── LightGBM_roc_curve.png
    └── LightGBM_pr_curve.png

mlruns/                                    # MLflow experiment data
```

---

## 8. Sonraki Adım

**Phase 3: PostgreSQL Database Layer** — İşlem, tahmin, metrik ve sistem loglarını saklayacak veritabanı şeması ve ORM modelleri oluşturulacak.
