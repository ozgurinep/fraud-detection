#!/bin/bash
# ============================================================
# Kaggle Credit Card Fraud Detection Dataset İndirme Scripti
# ============================================================
# Kullanım:
#   1. Kaggle API token'ınızı ~/.kaggle/kaggle.json olarak kaydedin
#      veya KAGGLE_USERNAME / KAGGLE_KEY env değişkenlerini set edin.
#   2. bash scripts/download_data.sh
# ============================================================

set -e

DATASET="mlg-ulb/creditcardfraud"
OUTPUT_DIR="data/raw"

echo "============================================"
echo "  Kaggle Fraud Detection Dataset Downloader"
echo "============================================"

# Kaggle CLI kontrolü
if ! command -v kaggle &> /dev/null; then
    echo "[INFO] kaggle CLI bulunamadı, pip ile yükleniyor..."
    pip install kaggle --quiet
fi

# Hedef klasör oluştur
mkdir -p "$OUTPUT_DIR"

# Veri zaten var mı kontrol et
if [ -f "$OUTPUT_DIR/creditcard.csv" ]; then
    echo "[INFO] creditcard.csv zaten mevcut ($OUTPUT_DIR/creditcard.csv)"
    echo "[INFO] Yeniden indirmek için dosyayı silin ve tekrar çalıştırın."
    exit 0
fi

echo "[INFO] Dataset indiriliyor: $DATASET"
kaggle datasets download -d "$DATASET" -p "$OUTPUT_DIR" --unzip

# İndirme doğrulama
if [ -f "$OUTPUT_DIR/creditcard.csv" ]; then
    FILE_SIZE=$(wc -c < "$OUTPUT_DIR/creditcard.csv")
    LINE_COUNT=$(wc -l < "$OUTPUT_DIR/creditcard.csv")
    echo "[OK] İndirme başarılı!"
    echo "     Dosya: $OUTPUT_DIR/creditcard.csv"
    echo "     Boyut: $FILE_SIZE bytes"
    echo "     Satır: $LINE_COUNT"
else
    echo "[ERROR] İndirme başarısız — creditcard.csv bulunamadı!"
    exit 1
fi

echo "============================================"
echo "  İndirme tamamlandı."
echo "============================================"
