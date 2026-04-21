# Phase 6: Streamlit Monitoring Dashboard

**Tarih:** Nisan 2026  
**Durum:** ✅ Tamamlandı

---

## 1. Genel Bakış

Bu phase'de PostgreSQL veritabanından okunan verilerle canlı monitoring dashboard'u oluşturuldu. Dark mode tasarım, gradient kartlar ve otomatik yenileme ile profesyonel bir izleme arayüzü sunulmaktadır.

---

## 2. Oluşturulan Dosyalar

| Dosya | Açıklama |
|---|---|
| `src/monitoring/queries.py` | Dashboard DB sorguları (6 fonksiyon) |
| `src/monitoring/alerts.py` | Eşik aşımı kontrolleri (fraud oranı, latency, FN) |
| `src/monitoring/__init__.py` | Package init |
| `dashboard/app.py` | Streamlit dashboard uygulaması |

---

## 3. Dashboard Bölümleri

### 3.1 Alert Paneli
- Fraud oranı > %5 → ⚠️ Uyarı
- Fraud oranı > %15 → 🚨 Kritik
- Ortalama latency > 50ms → ⚠️ Uyarı
- False negative > 5 → 🚨 Kritik
- İşlem yok (5dk) → ⚠️ Uyarı

### 3.2 Özet Kartları (5 metrik)
| Kart | Açıklama |
|---|---|
| 📊 Toplam İşlem | Zaman penceresindeki toplam tahmin sayısı |
| 🚨 Fraud Tespit | Fraud olarak sınıflandırılan işlem sayısı |
| 📈 Fraud Oranı | Yüzdesel fraud oranı |
| 🎯 Doğruluk | Gerçek etiket bilinen işlemlerdeki accuracy |
| ⚡ Ort. Süre | Ortalama tahmin süresi (ms) |

### 3.3 Zaman Serisi Grafiği
- Dakika bazında toplam işlem (area chart) ve fraud sayısı (bar)
- Dark mode uyumlu renk paleti

### 3.4 Confusion Matrix
- Gerçek etiket bilinen işlemler için TP/TN/FP/FN heatmap
- Seaborn ile profesyonel görselleştirme

### 3.5 Fraud Olasılık Dağılımı
- Histogram (50 bin) + 0.5 eşik çizgisi
- Normal/fraud ayrımını görselleştirme

### 3.6 Model Bilgisi
- Aktif model versiyonu
- Eğitim metrikleri (F1, Precision, Recall, ROC-AUC)

### 3.7 Son İşlemler Tablosu
- Son 50 işlem: ID, zaman, tutar, tahmin, olasılık, süre, doğruluk
- Fraud tahminler 🚨 ile işaretli

---

## 4. Sidebar Kontrolleri

| Kontrol | Açıklama |
|---|---|
| Yenileme Aralığı | 3-60 saniye arası slider |
| Zaman Penceresi | 5dk - 24 saat arası seçim |
| Hızlı Bağlantılar | API Docs, Health, MLflow UI |

---

## 5. Tasarım

- **Dark mode** tema (arka plan: #0e1117)
- **Gradient kartlar**: #1a1a2e → #16213e
- **Renk paleti**: Cyan (#53a8b6), Kırmızı (#e94560), Lacivert (#0f3460)
- **Otomatik yenileme**: `st.rerun()` ile configurable aralıkta

---

## 6. Çalıştırma

```bash
streamlit run dashboard/app.py --server.port 8501
```

---

## 7. Sonraki Adım

**Phase 7: Docker, Testing & Final Integration** — Tüm bileşenler Docker Compose ile birleştirilecek ve test suite yazılacak.
