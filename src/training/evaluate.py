"""
evaluate.py — Model Değerlendirme Modülü
==========================================
Eğitilmiş modelleri test seti üzerinde değerlendirir.
Metrikler: F1, Precision, Recall, ROC-AUC, PR-AUC, Confusion Matrix.

Accuracy birincil metrik olarak kullanılmaz (imbalanced dataset).
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # GUI backend olmadan çalıştır
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve,
)

logger = logging.getLogger(__name__)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray = None,
) -> dict:
    """
    Tüm sınıflandırma metriklerini hesaplar.

    Args:
        y_true: Gerçek etiketler
        y_pred: Tahmin edilen etiketler
        y_proba: Fraud sınıfı olasılıkları (ROC-AUC ve PR-AUC için)

    Returns:
        Metrik dict'i
    """
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

    # Confusion matrix bileşenleri
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    metrics.update({
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    })

    # Olasılık tabanlı metrikler
    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_proba))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None

    return metrics


def log_metrics_summary(model_name: str, metrics: dict) -> None:
    """
    Metrikleri okunabilir formatta loglar.
    """
    logger.info(f"\n{'=' * 50}")
    logger.info(f"  {model_name} — Değerlendirme Sonuçları")
    logger.info(f"{'=' * 50}")
    logger.info(f"  F1 Score:      {metrics['f1']:.4f}")
    logger.info(f"  Precision:     {metrics['precision']:.4f}")
    logger.info(f"  Recall:        {metrics['recall']:.4f}")
    logger.info(f"  Accuracy:      {metrics['accuracy']:.4f}")
    if metrics.get("roc_auc") is not None:
        logger.info(f"  ROC-AUC:       {metrics['roc_auc']:.4f}")
        logger.info(f"  PR-AUC:        {metrics['pr_auc']:.4f}")
    logger.info(f"  TP: {metrics['true_positives']}  |  "
                f"FP: {metrics['false_positives']}  |  "
                f"FN: {metrics['false_negatives']}  |  "
                f"TN: {metrics['true_negatives']}")
    logger.info(f"{'=' * 50}\n")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_path: str = None,
) -> str:
    """
    Confusion matrix heatmap'i çizer ve kaydeder.

    Args:
        y_true: Gerçek etiketler
        y_pred: Tahmin edilen etiketler
        model_name: Model adı (başlık için)
        output_path: PNG kayıt yolu (None ise otomatik oluşturulur)

    Returns:
        Kaydedilen dosya yolu
    """
    if output_path is None:
        os.makedirs("models/plots", exist_ok=True)
        output_path = f"models/plots/{model_name}_confusion_matrix.png"

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal (0)", "Fraud (1)"],
        yticklabels=["Normal (0)", "Fraud (1)"],
        ax=ax,
    )
    ax.set_xlabel("Tahmin Edilen", fontsize=12)
    ax.set_ylabel("Gerçek", fontsize=12)
    ax.set_title(f"{model_name} — Confusion Matrix", fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"Confusion matrix kaydedildi: {output_path}")
    return output_path


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str,
    output_path: str = None,
) -> str:
    """
    ROC eğrisini çizer ve kaydeder.
    """
    if output_path is None:
        os.makedirs("models/plots", exist_ok=True)
        output_path = f"models/plots/{model_name}_roc_curve.png"

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_val = roc_auc_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="#e94560", lw=2, label=f"ROC (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"{model_name} — ROC Curve", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"ROC curve kaydedildi: {output_path}")
    return output_path


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str,
    output_path: str = None,
) -> str:
    """
    Precision-Recall eğrisini çizer ve kaydeder.
    """
    if output_path is None:
        os.makedirs("models/plots", exist_ok=True)
        output_path = f"models/plots/{model_name}_pr_curve.png"

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall_vals, precision_vals, color="#0f3460", lw=2, label=f"PR (AP = {ap:.4f})")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"{model_name} — Precision-Recall Curve", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=11)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"PR curve kaydedildi: {output_path}")
    return output_path


def generate_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
) -> str:
    """
    Sklearn classification report string'i üretir.
    """
    report = classification_report(
        y_true, y_pred,
        target_names=["Normal", "Fraud"],
        digits=4,
    )
    logger.info(f"\n{model_name} — Classification Report:\n{report}")
    return report


def evaluate_model(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray = None,
    save_plots: bool = True,
) -> dict:
    """
    Tek bir modeli tam olarak değerlendirir:
    - Metrikleri hesapla
    - Logla
    - Grafikleri kaydet (opsiyonel)

    Args:
        model_name: Model adı
        y_true: Gerçek etiketler
        y_pred: Tahmin etiketleri
        y_proba: Fraud olasılıkları
        save_plots: Grafikleri kaydet?

    Returns:
        {
            "metrics": dict,
            "plots": dict,  # dosya yolları
            "report": str,  # classification report
        }
    """
    # Metrikler
    metrics = calculate_metrics(y_true, y_pred, y_proba)
    log_metrics_summary(model_name, metrics)

    # Classification report
    report = generate_classification_report(y_true, y_pred, model_name)

    # Grafikler
    plots = {}
    if save_plots:
        plots["confusion_matrix"] = plot_confusion_matrix(y_true, y_pred, model_name)
        if y_proba is not None:
            plots["roc_curve"] = plot_roc_curve(y_true, y_proba, model_name)
            plots["pr_curve"] = plot_precision_recall_curve(y_true, y_proba, model_name)

    return {
        "metrics": metrics,
        "plots": plots,
        "report": report,
    }
