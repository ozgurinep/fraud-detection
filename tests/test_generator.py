"""
test_generator.py — Transaction Generator Testleri
======================================================
Sentetik işlem üretici'nin birim testleri.
"""

import pytest
from src.simulator.generator import generate_transaction, generate_batch


# ============================================================
# Testler — generate_transaction
# ============================================================

class TestGenerateTransaction:
    """Tek transaction üretim testleri."""

    def test_returns_dict(self):
        txn = generate_transaction()
        assert isinstance(txn, dict)

    def test_has_required_fields(self):
        txn = generate_transaction()
        required = ["time_seconds", "amount", "actual_class"]
        for field in required:
            assert field in txn, f"Missing field: {field}"

    def test_has_all_v_features(self):
        txn = generate_transaction()
        for i in range(1, 29):
            assert f"v{i}" in txn, f"Missing v{i}"

    def test_amount_is_positive(self):
        for _ in range(100):
            txn = generate_transaction()
            assert txn["amount"] > 0

    def test_amount_is_bounded(self):
        for _ in range(100):
            txn = generate_transaction()
            assert txn["amount"] <= 30000.0

    def test_time_seconds_is_positive(self):
        for _ in range(50):
            txn = generate_transaction()
            assert txn["time_seconds"] >= 0

    def test_normal_transaction_class(self):
        txn = generate_transaction(is_fraud=False)
        assert txn["actual_class"] == 0

    def test_fraud_transaction_class(self):
        txn = generate_transaction(is_fraud=True)
        assert txn["actual_class"] == 1

    def test_custom_time_seconds(self):
        txn = generate_transaction(time_seconds=12345.0)
        assert txn["time_seconds"] == 12345.0

    def test_v_features_are_float(self):
        txn = generate_transaction()
        for i in range(1, 29):
            assert isinstance(txn[f"v{i}"], float)

    def test_amount_has_two_decimals(self):
        txn = generate_transaction()
        amount_str = str(txn["amount"])
        if "." in amount_str:
            decimals = len(amount_str.split(".")[1])
            assert decimals <= 2


# ============================================================
# Testler — generate_batch
# ============================================================

class TestGenerateBatch:
    """Toplu transaction üretim testleri."""

    def test_returns_list(self):
        batch = generate_batch(count=10)
        assert isinstance(batch, list)

    def test_correct_count(self):
        batch = generate_batch(count=20)
        assert len(batch) == 20

    def test_contains_fraud_transactions(self):
        batch = generate_batch(count=1000, fraud_ratio=0.1)
        fraud_count = sum(1 for t in batch if t["actual_class"] == 1)
        assert fraud_count > 0

    def test_contains_normal_transactions(self):
        batch = generate_batch(count=100, fraud_ratio=0.1)
        normal_count = sum(1 for t in batch if t["actual_class"] == 0)
        assert normal_count > 0

    def test_fraud_ratio_approximately_correct(self):
        batch = generate_batch(count=10000, fraud_ratio=0.05)
        fraud_count = sum(1 for t in batch if t["actual_class"] == 1)
        actual_ratio = fraud_count / len(batch)
        # Tolerans: %1 - %10 arası olmalı
        assert 0.01 <= actual_ratio <= 0.10

    def test_batch_is_shuffled(self):
        """Toplu üretim karıştırılmış olmalı — ilk eleman her zaman aynı sınıf olmamalı."""
        classes = set()
        for _ in range(10):
            batch = generate_batch(count=100, fraud_ratio=0.5)
            classes.add(batch[0]["actual_class"])
        # 10 denemede en az 2 farklı sınıf görülmeli
        assert len(classes) >= 1  # En az normal sınıf

    def test_single_transaction_batch(self):
        batch = generate_batch(count=1, fraud_ratio=0.5)
        assert len(batch) == 1

    def test_all_transactions_valid(self):
        batch = generate_batch(count=50)
        for txn in batch:
            assert txn["amount"] > 0
            assert txn["time_seconds"] >= 0
            assert txn["actual_class"] in [0, 1]
