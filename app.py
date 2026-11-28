"""
app.py — Entry point utama Streamlit
Halaman: Dashboard ringkasan & navigasi
"""
import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from utils.model_loader import load_all, model_files_exist
from utils.charts import mape_bar_chart, category_comparison_chart

# ── Konfigurasi halaman ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="RetailCast — Inventory Forecasting",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Card metric */
    [data-testid="stMetric"] {
        background: #1C1E2A;
        border: 1px solid #2E3148;
        border-radius: 12px;
        padding: 16px;
    }
    /* Sidebar nav label */
    section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
    /* Badge pill */
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-green  { background:#1a4731; color:#2ECC71; }
    .badge-red    { background:#4a1a1a; color:#FF6B6B; }
    .badge-blue   { background:#1a2a4a; color:#4F8BF9; }
    /* Divider tipis */
    hr { border-color: #2E3148; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    logo_path = os.path.join(os.path.dirname(__file__), "assets", "logo.png")
    if os.path.exists(logo_path):
        st.image(logo_path, use_container_width=True)
    st.markdown("## 🏪 RetailCast")
    st.caption("Retail Inventory Forecasting System")
    st.divider()
    st.markdown("""
    **Navigasi:**
    - 🏠 **Home** — Dashboard ini
    - 📈 **Forecast** — Prediksi masa depan
    - 📊 **Evaluasi** — Performa model
    - 🔍 **Data Explorer** — Eksplorasi dataset
    - ℹ️ **Tentang** — Info model & teknis
    """)
    st.divider()
    st.caption("Model: LSTM · Window: 30 hari")
    st.caption("Target: Units Sold & Inventory Level")


# ── Cek ketersediaan model ───────────────────────────────────────────────────
if not model_files_exist():
    st.error("❌ Folder `models/` belum berisi file model.")
    st.info("""
    **Cara setup:**
    1. Jalankan notebook `notebook_2_improved.ipynb` hingga selesai
    2. Pastikan folder `models/` tersalin ke direktori ini
    3. Refresh halaman ini
    """)
    st.stop()

# Load model
meta, models, scalers = load_all()
df_rekap = pd.DataFrame(meta["rekap_evaluasi"])
CATEGORY_MAP = meta["category_map"]


# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("# 🏪 RetailCast — Dashboard")
st.markdown("Sistem prediksi **Units Sold** dan **Inventory Level** berbasis LSTM per kategori produk.")
st.divider()


# ── KPI Cards ────────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)

avg_mape_us  = df_rekap["MAPE Units Sold (%)"].mean()
avg_mape_inv = df_rekap["MAPE Inventory (%)"].mean()
best_cat_us  = df_rekap.loc[df_rekap["MAPE Units Sold (%)"].idxmin(), "Kategori"]
best_cat_inv = df_rekap.loc[df_rekap["MAPE Inventory (%)"].idxmin(), "Kategori"]

col1.metric("📦 Kategori Dilatih",  f"{len(meta['categories'])} kategori")
col2.metric("🗓️ Window Size",        f"{meta['window_size']} hari")
col3.metric("📉 Avg MAPE Units Sold", f"{avg_mape_us:.1f}%",
            delta=f"Best: {best_cat_us}", delta_color="normal")
col4.metric("📉 Avg MAPE Inventory", f"{avg_mape_inv:.1f}%",
            delta=f"Best: {best_cat_inv}", delta_color="normal")
col5.metric("📅 Data Terakhir",      str(meta["last_date"].date()))

st.divider()


# ── Chart Row ────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([3, 2])

with col_left:
    st.subheader("📊 MAPE per Kategori")
    st.plotly_chart(mape_bar_chart(df_rekap), use_container_width=True)

with col_right:
    st.subheader("🕸️ Perbandingan Radar")
    st.plotly_chart(category_comparison_chart(df_rekap), use_container_width=True)


# ── Tabel Rekap ──────────────────────────────────────────────────────────────
st.divider()
st.subheader("📋 Rekap Evaluasi Model")

def color_mape(val):
    if val < 20:  return "color: #2ECC71"
    if val < 25:  return "color: #F1C40F"
    return "color: #FF6B6B"

styled_df = (
    df_rekap.style
    .map(color_mape, subset=["MAPE Units Sold (%)", "MAPE Inventory (%)"])
    .format({
        "MAE Units Sold":       "{:,.2f}",
        "MAPE Units Sold (%)":  "{:.2f}%",
        "MAE Inventory":        "{:,.2f}",
        "MAPE Inventory (%)":   "{:.2f}%",
    })
    .set_properties(**{"background-color": "#1C1E2A", "border-color": "#2E3148"})
)

st.dataframe(styled_df, use_container_width=True, height=220)
st.caption("🟢 MAPE < 20% Baik  |  🟡 20–25% Cukup  |  🔴 > 25% Perlu perbaikan")


# ── Quick Action ─────────────────────────────────────────────────────────────
st.divider()
st.subheader("🚀 Quick Action")
qc1, qc2, qc3 = st.columns(3)

with qc1:
    st.info("📈 **Buat Forecast**\n\nPrediksi penjualan & stok untuk kategori dan periode tertentu.")
    if st.button("Buka Forecast →", use_container_width=True, type="primary"):
        st.switch_page("pages/1_Forecast.py")

with qc2:
    st.info("📊 **Lihat Evaluasi**\n\nAnalisis performa model: loss curve, actual vs predicted.")
    if st.button("Buka Evaluasi →", use_container_width=True):
        st.switch_page("pages/2_Evaluasi.py")

with qc3:
    st.info("🔍 **Eksplorasi Data**\n\nVisualisasi tren historis per kategori dan produk.")
    if st.button("Buka Explorer →", use_container_width=True):
        st.switch_page("pages/3_Data_Explorer.py")
