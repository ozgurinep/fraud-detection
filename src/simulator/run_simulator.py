"""
run_simulator.py — Transaction Simulator Entry Point
=======================================================
Sonsuz döngüde sentetik işlemler üretip API'ye gönderir.

Kullanım:
    python -m src.simulator.run_simulator
    python -m src.simulator.run_simulator --tps 10 --fraud-ratio 0.01
"""

import os
import sys
import time
import signal
import logging
import argparse
from dotenv import load_dotenv

from src.simulator.generator import generate_transaction
from src.simulator.sender import TransactionSender

load_dotenv()

logger = logging.getLogger(__name__)

# Graceful shutdown flag
_shutdown = False


def signal_handler(signum, frame):
    """CTRL+C ile graceful shutdown."""
    global _shutdown
    _shutdown = True
    print("\n\n🛑 Durduruluyor... (son işlemler tamamlanıyor)")


def parse_args():
    """CLI argümanlarını parse eder."""
    parser = argparse.ArgumentParser(
        description="Fraud Detection Transaction Simulator"
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=None,
        help="API URL (default: .env'den SIMULATOR_API_URL)",
    )
    parser.add_argument(
        "--tps",
        type=float,
        default=None,
        help="Saniyede gönderilecek işlem sayısı (default: .env'den)",
    )
    parser.add_argument(
        "--fraud-ratio",
        type=float,
        default=None,
        help="Fraud oranı (0-1, default: .env'den)",
    )
    parser.add_argument(
        "--max-transactions",
        type=int,
        default=None,
        help="Maksimum işlem sayısı (default: sınırsız)",
    )
    parser.add_argument(
        "--no-wait-api",
        action="store_true",
        help="API hazır olana kadar beklemeyi atla",
    )
    return parser.parse_args()


def wait_for_api(sender: TransactionSender, max_retries: int = 30) -> bool:
    """
    API'nin hazır olmasını bekler.

    Args:
        sender: TransactionSender instance
        max_retries: Maksimum deneme sayısı

    Returns:
        True: API hazır, False: Timeout
    """
    print("⏳ API'nin hazır olması bekleniyor...")
    for i in range(max_retries):
        if sender.check_api_health():
            return True
        time.sleep(2)
        print(f"   Deneme {i + 1}/{max_retries}...")

    print("❌ API'ye bağlanılamadı — timeout!")
    return False


def run_simulator(args=None):
    """
    Ana simulator döngüsü.

    Sonsuz döngüde:
    1. Fraud/normal kararı ver (fraud_ratio'ya göre)
    2. Transaction üret
    3. API'ye gönder
    4. Sonucu logla
    5. Bekle (1/tps saniye)
    """
    global _shutdown

    if args is None:
        args = parse_args()

    # Parametreleri belirle
    api_url = args.api_url or os.getenv("SIMULATOR_API_URL", "http://localhost:8000")
    tps = args.tps or float(os.getenv("SIMULATOR_TRANSACTIONS_PER_SECOND", "5"))
    fraud_ratio = args.fraud_ratio or float(os.getenv("SIMULATOR_FRAUD_RATIO", "0.002"))
    max_txns = args.max_transactions

    interval = 1.0 / tps  # İşlemler arası bekleme süresi

    print(f"""
{'=' * 60}
  🎲 FRAUD DETECTION TRANSACTION SIMULATOR
{'=' * 60}
  API URL:          {api_url}
  TPS:              {tps} işlem/saniye
  Fraud Oranı:      {fraud_ratio * 100:.2f}%
  Maks İşlem:       {max_txns or 'Sınırsız'}
  Durdurma:         CTRL+C
{'=' * 60}
""")

    # Signal handler
    signal.signal(signal.SIGINT, signal_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, signal_handler)

    # Sender oluştur
    sender = TransactionSender(api_url=api_url)

    # API sağlık kontrolü
    if not args.no_wait_api:
        if not wait_for_api(sender):
            sender.close()
            sys.exit(1)

    print(f"\n🟢 Simulator başlatıldı — {tps} TPS\n")
    print("-" * 95)

    count = 0
    start_time = time.time()

    try:
        while not _shutdown:
            # Maks işlem kontrolü
            if max_txns and count >= max_txns:
                print(f"\n✅ Maksimum işlem sayısına ulaşıldı: {max_txns}")
                break

            # Fraud/normal kararı
            import random
            is_fraud = random.random() < fraud_ratio

            # Transaction üret
            transaction = generate_transaction(is_fraud=is_fraud)

            # API'ye gönder
            sender.send_transaction(transaction)

            count += 1

            # Bekleme (TPS ayarı)
            time.sleep(interval)

    except KeyboardInterrupt:
        pass
    finally:
        elapsed = time.time() - start_time
        print(f"\n⏱️  Çalışma süresi: {elapsed:.1f} saniye")
        print(f"📊 Gerçek TPS: {count / elapsed:.2f}" if elapsed > 0 else "")
        sender.print_summary()
        sender.close()


# ============================================================
# Doğrudan çalıştırma
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run_simulator()
