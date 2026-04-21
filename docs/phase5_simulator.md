# Phase 5: Transaction Simulator

**Tarih:** Nisan 2026  
**Durum:** ✅ Tamamlandı

---

## 1. Genel Bakış

Bu phase'de Kaggle dataset istatistiklerinden sentetik kredi kartı işlemleri üreten ve bunları FastAPI'ye gerçek zamanlı olarak gönderen simulator oluşturuldu.

---

## 2. Oluşturulan Dosyalar

| Dosya | Açıklama |
|---|---|
| `src/simulator/generator.py` | İstatistik tabanlı transaction üretici |
| `src/simulator/sender.py` | HTTP sender (httpx, renkli konsol çıktısı) |
| `src/simulator/run_simulator.py` | Simulator entry point (sonsuz döngü) |
| `src/simulator/__init__.py` | Package init |

---

## 3. Transaction Generator (`generator.py`)

### Normal vs Fraud İşlem Farkları

| Özellik | Normal İşlem | Fraud İşlem |
|---|---|---|
| **Amount** | Ortalama ~$88, normal dağılım | %40: çok küçük ($0.01-$5), %60: büyük (~$244) |
| **V1-V28** | Sıfıra yakın ortalama (PCA) | Kaydırılmış ortalamalar (V14: -8.44, V1: -4.77) |
| **Dağılım** | Standard normal | Geniş standart sapma |

### Dataset İstatistikleri

Generator, gerçek Kaggle dataset'inin istatistiksel özetini hardcode eder:
- Normal: 28 V-feature mean/std + amount/time istatistikleri
- Fraud: 28 V-feature mean/std + bimodal amount dağılımı

---

## 4. HTTP Sender (`sender.py`)

### Özellikler
- **httpx.Client** ile connection pooling (persistent connection)
- **ANSI renkli çıktı**: FRAUD → kırmızı, Normal → yeşil
- **Doğruluk takibi**: actual_class vs predicted_class karşılaştırma
- **Otomatik health check**: API'nin hazır olmasını bekler
- **İstatistik özeti**: Toplam, fraud, hata, doğruluk oranı

### Konsol Çıktı Formatı

```
[2026-04-21 14:32:01] TXN-550e8400 | Amount: $   149.62 | Prediction: FRAUD (93.4%) | ✗ Yanlış (Actual: Normal)
[2026-04-21 14:32:02] TXN-a1b2c3d4 | Amount: $    23.10 | Prediction: Normal (2.1%) | ✓ Doğru
```

---

## 5. Simulator Entry Point (`run_simulator.py`)

### CLI Argümanları

| Argüman | Varsayılan | Açıklama |
|---|---|---|
| `--api-url` | `.env`'den | API URL |
| `--tps` | 5 | Saniyede gönderilecek işlem |
| `--fraud-ratio` | 0.002 | Fraud oranı (0-1) |
| `--max-transactions` | Sınırsız | Maks işlem sayısı |
| `--no-wait-api` | False | API beklemeyi atla |

### Çalıştırma

```bash
# Varsayılan (5 TPS, %0.2 fraud)
python -m src.simulator.run_simulator

# Özelleştirilmiş
python -m src.simulator.run_simulator --tps 10 --fraud-ratio 0.01 --max-transactions 100
```

### Graceful Shutdown

- `CTRL+C` → Mevcut işlemi tamamlar
- Çalışma süresi, gerçek TPS ve istatistik özeti yazdırılır

---

## 6. Sonraki Adım

**Phase 6: Streamlit Monitoring Dashboard** — Veritabanından okunan verilerle canlı monitoring dashboard'u oluşturulacak.
