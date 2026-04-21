"""
train.py — Model Eğitim Modülü
================================
SMOTE ile dengelenmiş train set üzerinde birden fazla model eğitir,
her birini MLflow'a loglar ve en iyi modeli seçer.

Eğitilen Modeller:
- Logistic Regression (baseline)
- Random Forest (ensemble baseline)
- XGBoost (ana aday)
- LightGBM (alternatif)

En iyi model F1 Score'a göre seçilir.
"""

import os
import logging
import time
import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.training.evaluate import evaluate_model

logger = logging.getLogger(__name__)


# ============================================================
# Model tanımları
# ============================================================

def get_model_configs(random_state: int = 42) -> list[dict]:
    """
    Eğitilecek model konfigürasyonlarını döndürür.

    Returns:
        Her biri {"name", "model", "params"} içeren dict listesi
    """
    configs = [
        {
            "name": "LogisticRegression",
            "model": LogisticRegression(
                max_iter=1000,
                random_state=random_state,
                solver="lbfgs",
                n_jobs=-1,
            ),
            "params": {
                "max_iter": 1000,
                "solver": "lbfgs",
                "random_state": random_state,
            },
        },
        {
            "name": "RandomForest",
            "model": RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                random_state=random_state,
                n_jobs=-1,
            ),
            "params": {
                "n_estimators": 200,
                "max_depth": 15,
                "min_samples_split": 5,
                "random_state": random_state,
            },
        },
        {
            "name": "XGBoost",
            "model": XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=1,  # SMOTE sonrası dengeli, 1 yeterli
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=-1,
            ),
            "params": {
                "n_estimators": 300,
                "max_depth": 6,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "scale_pos_weight": 1,
                "eval_metric": "logloss",
                "random_state": random_state,
            },
        },
        {
            "name": "LightGBM",
            "model": LGBMClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                is_unbalance=False,  # SMOTE sonrası dengeli
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            ),
            "params": {
                "n_estimators": 300,
                "max_depth": 6,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "is_unbalance": False,
                "random_state": random_state,
            },
        },
    ]

    return configs


# ============================================================
# Eğitim fonksiyonları
# ============================================================

def train_single_model(
    model_config: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
) -> dict:
    """
    Tek bir modeli eğitir, değerlendirir ve MLflow'a loglar.

    Args:
        model_config: {"name", "model", "params"} dict'i
        X_train: Train feature'ları
        y_train: Train etiketleri
        X_test: Test feature'ları
        y_test: Test etiketleri
        feature_names: Feature isimleri

    Returns:
        {
            "name": str,
            "model": fitted model,
            "metrics": dict,
            "plots": dict,
            "training_time": float,
            "mlflow_run_id": str,
        }
    """
    name = model_config["name"]
    model = model_config["model"]
    params = model_config["params"]

    logger.info(f"\n{'#' * 60}")
    logger.info(f"  {name} EĞİTİMİ BAŞLIYOR")
    logger.info(f"{'#' * 60}")

    with mlflow.start_run(run_name=name) as run:
        # Parametreleri logla
        mlflow.log_params(params)
        mlflow.log_param("model_type", name)

        # Eğitim
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time

        logger.info(f"{name} eğitim süresi: {training_time:.2f} saniye")
        mlflow.log_metric("training_time_seconds", training_time)

        # Tahmin
        y_pred = model.predict(X_test)
        y_proba = None

        # Olasılık tahmini (destekliyorsa)
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]

        # Değerlendirme
        eval_result = evaluate_model(
            model_name=name,
            y_true=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            save_plots=True,
        )

        metrics = eval_result["metrics"]

        # Metrikleri MLflow'a logla
        mlflow.log_metric("f1_score", metrics["f1"])
        mlflow.log_metric("precision", metrics["precision"])
        mlflow.log_metric("recall", metrics["recall"])
        mlflow.log_metric("accuracy", metrics["accuracy"])
        if metrics.get("roc_auc") is not None:
            mlflow.log_metric("roc_auc", metrics["roc_auc"])
            mlflow.log_metric("pr_auc", metrics["pr_auc"])
        mlflow.log_metric("true_positives", metrics["true_positives"])
        mlflow.log_metric("true_negatives", metrics["true_negatives"])
        mlflow.log_metric("false_positives", metrics["false_positives"])
        mlflow.log_metric("false_negatives", metrics["false_negatives"])

        # Grafikleri MLflow artifact olarak logla
        for plot_name, plot_path in eval_result["plots"].items():
            if os.path.exists(plot_path):
                mlflow.log_artifact(plot_path, artifact_path="plots")

        # Modeli MLflow'a logla
        if name == "XGBoost":
            mlflow.xgboost.log_model(model, artifact_path="model")
        elif name == "LightGBM":
            mlflow.lightgbm.log_model(model, artifact_path="model")
        else:
            mlflow.sklearn.log_model(model, artifact_path="model")

        run_id = run.info.run_id
        logger.info(f"{name} MLflow Run ID: {run_id}")

    return {
        "name": name,
        "model": model,
        "metrics": metrics,
        "plots": eval_result["plots"],
        "training_time": training_time,
        "mlflow_run_id": run_id,
    }


def train_all_models(
    train_path: str = "data/processed/train_resampled.csv",
    test_path: str = "data/processed/test.csv",
    target_col: str = "Class",
    mlflow_experiment_name: str = "fraud-detection",
    random_state: int = 42,
) -> list[dict]:
    """
    Tüm modelleri eğitir.

    Args:
        train_path: SMOTE sonrası train set yolu
        test_path: Test set yolu
        target_col: Hedef değişken kolonu
        mlflow_experiment_name: MLflow experiment adı
        random_state: Rastgelelik seed'i

    Returns:
        Model sonuçlarının listesi (train_single_model çıktıları)
    """
    logger.info("=" * 60)
    logger.info("MODEL EĞİTİM PIPELINE'I BAŞLATILIYOR")
    logger.info("=" * 60)

    # Veri yükleme
    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Train dosyası bulunamadı: {train_path}\n"
            "Lütfen önce SMOTE pipeline'ını çalıştırın."
        )
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test dosyası bulunamadı: {test_path}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    logger.info(f"Train set: {train_df.shape}")
    logger.info(f"Test set: {test_df.shape}")

    # Feature / target ayırma
    feature_names = [col for col in train_df.columns if col != target_col]
    X_train = train_df[feature_names].values
    y_train = train_df[target_col].values
    X_test = test_df[feature_names].values
    y_test = test_df[target_col].values

    # MLflow experiment oluştur
    mlflow.set_experiment(mlflow_experiment_name)
    logger.info(f"MLflow experiment: {mlflow_experiment_name}")

    # Model konfigürasyonları
    configs = get_model_configs(random_state=random_state)

    # Tüm modelleri eğit
    results = []
    for config in configs:
        try:
            result = train_single_model(
                model_config=config,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                feature_names=feature_names,
            )
            results.append(result)
        except Exception as e:
            logger.error(f"{config['name']} eğitimi BAŞARISIZ: {e}", exc_info=True)

    return results


def select_best_model(
    results: list[dict],
    metric: str = "f1",
    model_save_path: str = "models/best_model.pkl",
) -> dict:
    """
    En iyi modeli F1 Score'a göre seçer ve kaydeder.

    Args:
        results: train_all_models çıktısı
        metric: Seçim kriteri metriki
        model_save_path: Model kayıt yolu

    Returns:
        En iyi model sonuç dict'i (ek olarak "saved_path" dahil)
    """
    if not results:
        raise ValueError("Hiçbir model başarılı şekilde eğitilemedi!")

    # En iyi modeli seç
    best = max(results, key=lambda r: r["metrics"].get(metric, 0))

    logger.info(f"\n{'*' * 60}")
    logger.info(f"  🏆 EN İYİ MODEL: {best['name']}")
    logger.info(f"  F1 Score: {best['metrics']['f1']:.4f}")
    logger.info(f"  Precision: {best['metrics']['precision']:.4f}")
    logger.info(f"  Recall: {best['metrics']['recall']:.4f}")
    if best["metrics"].get("roc_auc") is not None:
        logger.info(f"  ROC-AUC: {best['metrics']['roc_auc']:.4f}")
        logger.info(f"  PR-AUC: {best['metrics']['pr_auc']:.4f}")
    logger.info(f"{'*' * 60}\n")

    # Kaydet
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    joblib.dump(best["model"], model_save_path)
    best["saved_path"] = model_save_path
    logger.info(f"En iyi model kaydedildi: {model_save_path}")

    # Karşılaştırma tablosu logla
    logger.info("\n📊 MODEL KARŞILAŞTIRMA TABLOSU:")
    logger.info(f"{'Model':<22} {'F1':>8} {'Prec':>8} {'Recall':>8} {'ROC-AUC':>9} {'Süre(s)':>9}")
    logger.info("-" * 68)
    for r in sorted(results, key=lambda x: x["metrics"]["f1"], reverse=True):
        m = r["metrics"]
        roc = f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "N/A"
        marker = " 🏆" if r["name"] == best["name"] else ""
        logger.info(
            f"{r['name']:<22} {m['f1']:>8.4f} {m['precision']:>8.4f} "
            f"{m['recall']:>8.4f} {roc:>9} {r['training_time']:>8.2f}s{marker}"
        )

    return best


# ============================================================
# Doğrudan çalıştırma
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    results = train_all_models()
    best = select_best_model(results)
    print(f"\n✅ En iyi model: {best['name']} (F1: {best['metrics']['f1']:.4f})")
