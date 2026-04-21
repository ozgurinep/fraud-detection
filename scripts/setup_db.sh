#!/bin/bash
# ============================================================
# PostgreSQL Veritabanı Kurulum Scripti
# ============================================================
# Kullanım:
#   bash scripts/setup_db.sh
#
# Ön koşullar:
#   - PostgreSQL 15+ kurulu ve çalışıyor olmalı
#   - .env dosyası mevcut olmalı (veya ortam değişkenleri set edilmiş olmalı)
# ============================================================

set -e

# .env dosyasını yükle
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
    echo "[INFO] .env dosyası yüklendi"
fi

# Varsayılan değerler
DB_HOST="${POSTGRES_HOST:-localhost}"
DB_PORT="${POSTGRES_PORT:-5432}"
DB_NAME="${POSTGRES_DB:-fraud_detection}"
DB_USER="${POSTGRES_USER:-fraud_user}"
DB_PASSWORD="${POSTGRES_PASSWORD:-your_secure_password}"

echo "============================================"
echo "  PostgreSQL Veritabanı Kurulumu"
echo "============================================"
echo "  Host: $DB_HOST:$DB_PORT"
echo "  Database: $DB_NAME"
echo "  User: $DB_USER"
echo "============================================"

# PostgreSQL bağlantı kontrolü
echo ""
echo "[INFO] PostgreSQL bağlantısı kontrol ediliyor..."
if ! pg_isready -h "$DB_HOST" -p "$DB_PORT" > /dev/null 2>&1; then
    echo "[ERROR] PostgreSQL sunucusuna bağlanılamıyor ($DB_HOST:$DB_PORT)"
    echo "[TIP]   PostgreSQL'in çalıştığından emin olun:"
    echo "        - Docker: docker-compose up -d postgres"
    echo "        - Local:  sudo systemctl start postgresql"
    exit 1
fi
echo "[OK] PostgreSQL çalışıyor"

# Veritabanı oluştur (yoksa)
echo ""
echo "[INFO] Veritabanı oluşturuluyor (yoksa atlanır)..."
PGPASSWORD="$DB_PASSWORD" psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d postgres \
    -tc "SELECT 1 FROM pg_database WHERE datname = '$DB_NAME'" | grep -q 1 || \
    PGPASSWORD="$DB_PASSWORD" createdb -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" "$DB_NAME"

echo "[OK] Veritabanı hazır: $DB_NAME"

# Şemayı uygula
echo ""
echo "[INFO] Şema uygulanıyor..."
PGPASSWORD="$DB_PASSWORD" psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" \
    -f src/database/migrations/init_schema.sql

echo "[OK] Şema başarıyla uygulandı"

# Tablo kontrolü
echo ""
echo "[INFO] Tablolar kontrol ediliyor..."
PGPASSWORD="$DB_PASSWORD" psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" \
    -c "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' ORDER BY table_name;"

echo ""
echo "============================================"
echo "  ✅ Veritabanı kurulumu tamamlandı!"
echo "============================================"
