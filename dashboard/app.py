"""
app.py — Streamlit Monitoring Dashboard
==========================================
Fraud Detection sisteminin canlı monitoring arayüzü.

Çalıştırma:
    streamlit run dashboard/app.py --server.port 8501

Bölümler:
1. Özet Kartları (toplam işlem, fraud sayısı, oran, doğruluk)
2. Alert Paneli (fraud oranı, latency uyarıları)
3. Zaman Serisi Grafiği (dakika bazında işlem/fraud)
4. Confusion Matrix (gerçek etiket bilinen işlemler)
5. Fraud Olasılık Dağılımı (histogram)
6. Son İşlemler Tablosu
7. Model Bilgisi
"""

import os
import sys
import time
import logging

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv

# Proje root'unu path'e ekle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

load_dotenv()

from src.database.connection import get_engine, get_session_factory
from src.monitoring.queries import (
    get_summary_stats,
    get_time_series,
    get_confusion_matrix_data,
    get_recent_transactions,
    get_fraud_probability_distribution,
    get_model_info,
)
from src.monitoring.alerts import check_alerts

logger = logging.getLogger(__name__)

# ============================================================
# Sayfa yapılandırması
# ============================================================

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Custom CSS
# ============================================================

st.markdown("""
<style>
    /* Genel tema */
    .stApp {
        background-color: #0e1117;
    }

    /* Metrik kartları */
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }

    div[data-testid="metric-container"] label {
        color: #a0aec0 !important;
        font-weight: 500;
    }

    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
    }

    /* Başlık */
    .dashboard-title {
        background: linear-gradient(120deg, #e94560, #0f3460);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0;
    }

    .dashboard-subtitle {
        color: #718096;
        text-align: center;
        font-size: 1.1rem;
        margin-top: 0;
    }

    /* Tablo stili */
    .dataframe {
        border-radius: 8px;
        overflow: hidden;
    }

    /* Alert kartları */
    .alert-warning {
        background: linear-gradient(135deg, #44370a 0%, #3a2e06 100%);
        border-left: 4px solid #f0a500;
        padding: 12px 16px;
        border-radius: 8px;
        margin-bottom: 8px;
        color: #fbd38d;
    }

    .alert-critical {
        background: linear-gradient(135deg, #3b0f0f 0%, #4a0d0d 100%);
        border-left: 4px solid #e94560;
        padding: 12px 16px;
        border-radius: 8px;
        margin-bottom: 8px;
        color: #feb2b2;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Session oluşturma
# ============================================================

@st.cache_resource
def init_db():
    """Veritabanı bağlantısını başlat (cache edilir)."""
    try:
        engine = get_engine()
        SessionLocal = get_session_factory(engine)
        return SessionLocal
    except Exception as e:
        st.error(f"Veritabanı bağlantısı kurulamadı: {e}")
        return None


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.markdown("## ⚙️ Ayarlar")

    refresh_interval = st.slider(
        "Yenileme Aralığı (saniye)",
        min_value=3,
        max_value=60,
        value=int(os.getenv("DASHBOARD_REFRESH_INTERVAL", "5")),
        step=1,
    )

    time_window = st.selectbox(
        "Zaman Penceresi",
        options=[5, 10, 15, 30, 60, 120, 360, 720, 1440],
        index=3,
        format_func=lambda x: f"Son {x} dakika" if x < 60 else f"Son {x // 60} saat",
    )

    st.markdown("---")
    st.markdown("### 🔗 Hızlı Bağlantılar")
    api_url = os.getenv("SIMULATOR_API_URL", "http://localhost:8000")
    st.markdown(f"- [API Docs]({api_url}/docs)")
    st.markdown(f"- [API Health]({api_url}/health)")
    st.markdown("- [MLflow UI](http://localhost:5000)")

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#718096; font-size:0.85rem'>"
        "Fraud Detection v1.0<br>AI-Powered Real-Time System"
        "</div>",
        unsafe_allow_html=True,
    )


# ============================================================
# Ana dashboard
# ============================================================

st.markdown('<h1 class="dashboard-title">🛡️ Fraud Detection Dashboard</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="dashboard-subtitle">AI-Powered Real-Time Credit Card Fraud Detection Monitoring</p>',
    unsafe_allow_html=True,
)

st.markdown("")

# DB bağlantısı
SessionLocal = init_db()

if SessionLocal is None:
    st.error("⚠️ Veritabanı bağlantısı kurulamadı. Lütfen PostgreSQL'in çalıştığından emin olun.")
    st.stop()

db = SessionLocal()

try:
    # ─────────────────────────────────────────────
    # 1. ALERT PANELİ
    # ─────────────────────────────────────────────
    alerts = check_alerts(db, minutes=time_window)
    if alerts:
        for alert in alerts:
            css_class = "alert-critical" if alert["level"] == "critical" else "alert-warning"
            st.markdown(
                f'<div class="{css_class}">{alert["message"]}</div>',
                unsafe_allow_html=True,
            )
        st.markdown("")

    # ─────────────────────────────────────────────
    # 2. ÖZET KARTLARI
    # ─────────────────────────────────────────────
    stats = get_summary_stats(db, minutes=time_window)

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            label="📊 Toplam İşlem",
            value=f"{stats['total_transactions']:,}",
        )
    with col2:
        st.metric(
            label="🚨 Fraud Tespit",
            value=f"{stats['total_frauds']:,}",
        )
    with col3:
        st.metric(
            label="📈 Fraud Oranı",
            value=f"%{stats['fraud_rate']:.2f}",
        )
    with col4:
        st.metric(
            label="🎯 Doğruluk",
            value=f"%{stats['accuracy']:.1f}",
        )
    with col5:
        st.metric(
            label="⚡ Ort. Süre",
            value=f"{stats['avg_processing_time_ms']:.1f}ms",
        )

    st.markdown("")

    # ─────────────────────────────────────────────
    # 3. GRAFİKLER — Üst Satır
    # ─────────────────────────────────────────────
    chart_col1, chart_col2 = st.columns([2, 1])

    with chart_col1:
        st.markdown("### 📈 İşlem & Fraud Zaman Serisi")
        ts_data = get_time_series(db, minutes=time_window)

        if not ts_data.empty:
            fig, ax = plt.subplots(figsize=(12, 4))
            fig.patch.set_facecolor("#0e1117")
            ax.set_facecolor("#1a1a2e")

            ax.fill_between(
                ts_data["minute"], ts_data["total_count"],
                alpha=0.3, color="#53a8b6", label="Toplam İşlem",
            )
            ax.plot(
                ts_data["minute"], ts_data["total_count"],
                color="#53a8b6", linewidth=2,
            )
            ax.bar(
                ts_data["minute"], ts_data["fraud_count"],
                width=0.0005, color="#e94560", alpha=0.8, label="Fraud",
            )

            ax.legend(facecolor="#1a1a2e", edgecolor="#0f3460", labelcolor="white")
            ax.set_xlabel("Zaman", color="white")
            ax.set_ylabel("İşlem Sayısı", color="white")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_color("#0f3460")
            ax.grid(alpha=0.15, color="white")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("📭 Henüz zaman serisi verisi yok.")

    with chart_col2:
        st.markdown("### 🔢 Confusion Matrix")
        cm_data = get_confusion_matrix_data(db, minutes=time_window)
        cm_total = sum(cm_data.values())

        if cm_total > 0:
            cm_array = np.array([
                [cm_data["tn"], cm_data["fp"]],
                [cm_data["fn"], cm_data["tp"]],
            ])

            fig, ax = plt.subplots(figsize=(5, 4))
            fig.patch.set_facecolor("#0e1117")
            ax.set_facecolor("#1a1a2e")

            sns.heatmap(
                cm_array,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["Normal", "Fraud"],
                yticklabels=["Normal", "Fraud"],
                ax=ax,
                cbar=False,
                annot_kws={"size": 16, "weight": "bold"},
                linewidths=2,
                linecolor="#0f3460",
            )
            ax.set_xlabel("Tahmin", color="white", fontsize=12)
            ax.set_ylabel("Gerçek", color="white", fontsize=12)
            ax.tick_params(colors="white")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("📭 Confusion matrix için yeterli veri yok.")

    # ─────────────────────────────────────────────
    # 4. GRAFİKLER — Alt Satır
    # ─────────────────────────────────────────────
    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:
        st.markdown("### 📊 Fraud Olasılık Dağılımı")
        prob_data = get_fraud_probability_distribution(db, minutes=time_window)

        if not prob_data.empty:
            fig, ax = plt.subplots(figsize=(8, 4))
            fig.patch.set_facecolor("#0e1117")
            ax.set_facecolor("#1a1a2e")

            ax.hist(
                prob_data["fraud_probability"],
                bins=50,
                color="#53a8b6",
                edgecolor="#0f3460",
                alpha=0.8,
            )
            ax.axvline(x=0.5, color="#e94560", linestyle="--", linewidth=2, label="Eşik (0.5)")
            ax.legend(facecolor="#1a1a2e", edgecolor="#0f3460", labelcolor="white")
            ax.set_xlabel("Fraud Olasılığı", color="white")
            ax.set_ylabel("Frekans", color="white")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_color("#0f3460")
            ax.grid(alpha=0.15, color="white")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("📭 Olasılık dağılımı için yeterli veri yok.")

    with chart_col4:
        st.markdown("### 🤖 Model Bilgisi")
        model_info = get_model_info(db)

        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #1a1a2e, #16213e);
            border: 1px solid #0f3460;
            border-radius: 12px;
            padding: 20px;
        ">
            <h4 style="color: #53a8b6; margin-top: 0;">Aktif Model</h4>
            <p style="color: #e2e8f0; font-size: 1.2rem; font-weight: bold;">
                {model_info['model_version']}
            </p>
        </div>
        """, unsafe_allow_html=True)

        if model_info.get("latest_metrics"):
            m = model_info["latest_metrics"]
            metric_col1, metric_col2 = st.columns(2)
            with metric_col1:
                st.metric("F1 Score", f"{m.get('f1_score', 0):.4f}")
                st.metric("Precision", f"{m.get('precision', 0):.4f}")
            with metric_col2:
                st.metric("Recall", f"{m.get('recall', 0):.4f}")
                st.metric("ROC-AUC", f"{m.get('roc_auc', 0):.4f}")

    # ─────────────────────────────────────────────
    # 5. SON İŞLEMLER TABLOSU
    # ─────────────────────────────────────────────
    st.markdown("### 📋 Son İşlemler")
    recent = get_recent_transactions(db, limit=50)

    if not recent.empty:
        # Renklendirme fonksiyonu
        def color_prediction(val):
            if val == 1:
                return "color: #e94560; font-weight: bold;"
            return "color: #48bb78;"

        def color_correctness(val):
            if val is True:
                return "color: #48bb78;"
            elif val is False:
                return "color: #e94560;"
            return "color: #a0aec0;"

        # Kolon etiketleri
        display_df = recent.rename(columns={
            "transaction_id": "İşlem ID",
            "predicted_at": "Zaman",
            "amount": "Tutar ($)",
            "predicted_class": "Tahmin",
            "fraud_probability": "Fraud Olasılığı",
            "processing_time_ms": "Süre (ms)",
            "actual_class": "Gerçek",
            "is_correct": "Doğru?",
        })

        # Tahmin etiketlerini dönüştür
        display_df["Tahmin"] = display_df["Tahmin"].map({0: "Normal", 1: "🚨 FRAUD"})
        display_df["Gerçek"] = display_df["Gerçek"].map({0: "Normal", 1: "Fraud", None: "?"})
        display_df["Doğru?"] = display_df["Doğru?"].map({True: "✓", False: "✗", None: "?"})

        st.dataframe(
            display_df,
            use_container_width=True,
            height=400,
        )
    else:
        st.info("📭 Henüz işlem verisi yok. Simulator'ı başlatın.")

finally:
    db.close()

# ============================================================
# Otomatik yenileme
# ============================================================
time.sleep(refresh_interval)
st.rerun()
