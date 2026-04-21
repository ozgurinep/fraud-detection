"""
run_pipeline.py — Tüm ML Pipeline Entry Point
================================================
Preprocessing → SMOTE → Model Eğitimi → Değerlendirme → En İyi Model Seçimi

Kullanım:
    python -m src.training.run_pipeline
    python -m src.training.run_pipeline --raw-path data/raw/creditcard.csv
"""

import os
import sys
import logging
import argparse
import time
from dotenv import load_dotenv

from src.training.preprocess import run_preprocessing
from src.training.smote import run_smote
from src.training.train import train_all_models, select_best_model

# .env dosyasını yükle
load_dotenv()

logger = logging.getLogger(__name__)


def parse_args():
    """Komut satırı argümanlarını parse eder."""
    parser = argparse.ArgumentParser(
        description="Fraud Detection ML Pipeline — Preprocessing → SMOTE → Training → Selection"
    )
    parser.add_argument(
        "--raw-path",
        type=str,
        default="data/raw/creditcard.csv",
        help="Ham veri dosyası yolu (default: data/raw/creditcard.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed",
        help="İşlenmiş veri çıktı klasörü (default: data/processed)",
    )
    parser.add_argument(
        "--model-save-path",
        type=str,
        default="models/best_model.pkl",
        help="En iyi model kayıt yolu (default: models/best_model.pkl)",
    )
    parser.add_argument(
        "--scaler-path",
        type=str,
        default="models/scaler.pkl",
        help="Scaler kayıt yolu (default: models/scaler.pkl)",
    )
    parser.add_argument(
        "--mlflow-experiment",
        type=str,
        default="fraud-detection",
        help="MLflow experiment adı (default: fraud-detection)",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        type=str,
        default=None,
        help="MLflow tracking URI (default: .env'den MLFLOW_TRACKING_URI)",
    )
    parser.add_argument(
        "--skip-preprocessing",
        action="store_true",
        help="Preprocessing adımını atla (işlenmiş veri zaten varsa)",
    )
    parser.add_argument(
        "--skip-smote",
        action="store_true",
        help="SMOTE adımını atla (resampled veri zaten varsa)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Rastgelelik seed'i (default: 42)",
    )

    return parser.parse_args()


def run_full_pipeline(args=None) -> dict:
    """
    Tüm pipeline'ı çalıştırır.

    Returns:
        {
            "preprocessing": dict veya None,
            "smote": dict veya None,
            "training_results": list[dict],
            "best_model": dict,
            "total_time": float,
        }
    """
    if args is None:
        args = parse_args()

    total_start = time.time()

    logger.info("🚀" + "=" * 58)
    logger.info("  FRAUD DETECTION ML PIPELINE")
    logger.info("=" * 60)

    # MLflow tracking URI
    import mlflow
    tracking_uri = args.mlflow_tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "./mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    logger.info(f"MLflow Tracking URI: {tracking_uri}")

    results = {}

    # ── STEP 1: Preprocessing ──────────────────────────────
    if not args.skip_preprocessing:
        logger.info("\n📋 STEP 1/3: Preprocessing başlatılıyor...")
        step_start = time.time()
        results["preprocessing"] = run_preprocessing(
            raw_path=args.raw_path,
            output_dir=args.output_dir,
            scaler_path=args.scaler_path,
            random_state=args.random_state,
        )
        logger.info(f"⏱️  Preprocessing süresi: {time.time() - step_start:.2f}s")
    else:
        logger.info("\n⏭️  STEP 1/3: Preprocessing atlandı (--skip-preprocessing)")
        results["preprocessing"] = None

    # ── STEP 2: SMOTE ──────────────────────────────────────
    train_path = os.path.join(args.output_dir, "train.csv")
    resampled_path = os.path.join(args.output_dir, "train_resampled.csv")

    if not args.skip_smote:
        logger.info("\n📋 STEP 2/3: SMOTE başlatılıyor...")
        step_start = time.time()
        results["smote"] = run_smote(
            train_path=train_path,
            output_path=resampled_path,
            random_state=args.random_state,
        )
        logger.info(f"⏱️  SMOTE süresi: {time.time() - step_start:.2f}s")
    else:
        logger.info("\n⏭️  STEP 2/3: SMOTE atlandı (--skip-smote)")
        results["smote"] = None

    # ── STEP 3: Model Eğitimi ─────────────────────────────
    test_path = os.path.join(args.output_dir, "test.csv")

    logger.info("\n📋 STEP 3/3: Model eğitimi başlatılıyor...")
    step_start = time.time()
    training_results = train_all_models(
        train_path=resampled_path,
        test_path=test_path,
        mlflow_experiment_name=args.mlflow_experiment,
        random_state=args.random_state,
    )
    logger.info(f"⏱️  Model eğitim süresi: {time.time() - step_start:.2f}s")

    results["training_results"] = training_results

    # ── En İyi Model Seçimi ───────────────────────────────
    best = select_best_model(
        results=training_results,
        model_save_path=args.model_save_path,
    )
    results["best_model"] = best

    # ── Özet ──────────────────────────────────────────────
    total_time = time.time() - total_start
    results["total_time"] = total_time

    logger.info("\n" + "=" * 60)
    logger.info("  ✅ PIPELINE TAMAMLANDI")
    logger.info(f"  Toplam süre: {total_time:.2f} saniye")
    logger.info(f"  En iyi model: {best['name']} (F1: {best['metrics']['f1']:.4f})")
    logger.info(f"  Kaydedilen model: {best['saved_path']}")
    logger.info(f"  Scaler: {args.scaler_path}")
    logger.info("=" * 60)

    return results


# ============================================================
# Doğrudan çalıştırma
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )

    result = run_full_pipeline()
