"""
sender.py — HTTP İstek Gönderici
====================================
Üretilen transaction'ları FastAPI /predict endpoint'ine gönderir.
Sonuçları formatlanmış şekilde konsola loglar.
"""

import logging
import httpx
from typing import Optional

logger = logging.getLogger(__name__)

# Konsol çıktı renkleri (ANSI)
RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
RESET = "\033[0m"
BOLD = "\033[1m"


class TransactionSender:
    """
    HTTP client ile transaction'ları API'ye gönderir.
    Connection pooling için httpx.Client kullanır.
    """

    def __init__(self, api_url: str = "http://localhost:8000"):
        self.api_url = api_url.rstrip("/")
        self.predict_url = f"{self.api_url}/predict"
        self.health_url = f"{self.api_url}/health"
        self.client = httpx.Client(timeout=30.0)
        self._sent_count = 0
        self._fraud_count = 0
        self._error_count = 0
        self._correct_count = 0

    def check_api_health(self) -> bool:
        """
        API sağlık kontrolü yapar.

        Returns:
            True: API hazır, False: API hazır değil
        """
        try:
            response = self.client.get(self.health_url)
            data = response.json()
            if data.get("model_loaded") and data.get("database_connected"):
                logger.info(
                    f"{GREEN}✓ API hazır — "
                    f"Model: {data.get('model_version', 'N/A')}, "
                    f"DB: bağlı{RESET}"
                )
                return True
            else:
                logger.warning(
                    f"{YELLOW}⚠ API degraded — "
                    f"Model: {data.get('model_loaded')}, "
                    f"DB: {data.get('database_connected')}{RESET}"
                )
                return False
        except Exception as e:
            logger.error(f"{RED}✗ API'ye bağlanılamıyor: {e}{RESET}")
            return False

    def send_transaction(self, transaction: dict) -> Optional[dict]:
        """
        Tek bir transaction'ı API'ye gönderir.

        Args:
            transaction: generator.generate_transaction() çıktısı

        Returns:
            API response dict'i veya None (hata durumunda)
        """
        try:
            response = self.client.post(
                self.predict_url,
                json=transaction,
            )
            response.raise_for_status()
            result = response.json()

            self._sent_count += 1
            if result.get("is_fraud"):
                self._fraud_count += 1

            # Doğruluk kontrolü
            actual = transaction.get("actual_class")
            predicted = result.get("predicted_class")
            correct = None
            if actual is not None:
                correct = actual == predicted
                if correct:
                    self._correct_count += 1

            # Konsol çıktısı
            self._log_result(transaction, result, correct)

            return result

        except httpx.HTTPStatusError as e:
            self._error_count += 1
            logger.error(
                f"{RED}✗ HTTP Hatası: {e.response.status_code} — "
                f"{e.response.text[:200]}{RESET}"
            )
            return None
        except Exception as e:
            self._error_count += 1
            logger.error(f"{RED}✗ Gönderim hatası: {e}{RESET}")
            return None

    def _log_result(
        self,
        transaction: dict,
        result: dict,
        correct: Optional[bool],
    ) -> None:
        """Sonucu formatlanmış şekilde loglar."""
        from datetime import datetime

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        txn_id = result.get("transaction_id", "N/A")[:8]
        amount = transaction.get("amount", 0)
        prob = result.get("fraud_probability", 0) * 100
        is_fraud = result.get("is_fraud", False)

        # Tahmin etiketi
        if is_fraud:
            pred_label = f"{RED}{BOLD}FRAUD{RESET}"
        else:
            pred_label = f"{GREEN}Normal{RESET}"

        # Doğruluk etiketi
        if correct is True:
            correct_label = f"{GREEN}✓ Doğru{RESET}"
        elif correct is False:
            actual = transaction.get("actual_class", "?")
            actual_str = "Fraud" if actual == 1 else "Normal"
            correct_label = f"{RED}✗ Yanlış (Actual: {actual_str}){RESET}"
        else:
            correct_label = f"{YELLOW}? Bilinmiyor{RESET}"

        print(
            f"[{now}] TXN-{txn_id} | "
            f"Amount: ${amount:>10.2f} | "
            f"Prediction: {pred_label} ({prob:.1f}%) | "
            f"{correct_label}"
        )

    def get_summary(self) -> dict:
        """Gönderim istatistiklerini döndürür."""
        return {
            "sent": self._sent_count,
            "frauds_detected": self._fraud_count,
            "errors": self._error_count,
            "correct_predictions": self._correct_count,
            "accuracy": (
                self._correct_count / self._sent_count * 100
                if self._sent_count > 0 else 0
            ),
        }

    def print_summary(self) -> None:
        """Gönderim özetini konsola yazdırır."""
        s = self.get_summary()
        print(f"\n{'=' * 60}")
        print(f"  {BOLD}SIMULATOR ÖZETİ{RESET}")
        print(f"{'=' * 60}")
        print(f"  Gönderilen:       {s['sent']}")
        print(f"  Fraud tespit:     {s['frauds_detected']}")
        print(f"  Hatalar:          {s['errors']}")
        print(f"  Doğru tahmin:     {s['correct_predictions']}")
        print(f"  Doğruluk:         {s['accuracy']:.1f}%")
        print(f"{'=' * 60}\n")

    def close(self):
        """HTTP client'ı kapatır."""
        self.client.close()
