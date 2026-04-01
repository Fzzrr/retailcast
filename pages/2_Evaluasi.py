"""
pages/2_Evaluasi.py
Halaman evaluasi model: rekap MAPE/MAE, perbandingan per kategori,
dan visualisasi plot training.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os

from utils.model_loader import load_all
from utils.charts import mape_bar_chart, category_comparison_chart

st.set_page_config(page_title="Evaluasi — RetailCast", page_icon="📊", layout="wide")

st.markdown("""
<style>
    [data-testid="metric-container"] {
        background:#1C1E2A; border:1px solid #2E3148; border-radius:12px; padding:16px;
    }
</style>
""", unsafe_allow_html=True)

meta, models, scalers = load_all()
df_rekap     = pd.DataFrame(meta["rekap_evaluasi"])
CATEGORY_MAP = meta["category_map"]

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("# 📊 Evaluasi Model")
st.markdown("Performa model LSTM per kategori berdasarkan metrik **MAE** dan **MAPE**.")
st.divider()

# ── Summary KPI ──────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)

col1.metric("📉 Avg MAPE Units Sold",
            f"{df_rekap['MAPE Units Sold (%)'].mean():.2f}%")
col2.metric("📉 Avg MAPE Inventory",
            f"{df_rekap['MAPE Inventory (%)'].mean():.2f}%")
col3.metric("🏆 Best MAPE Units Sold",
            f"{df_rekap['MAPE Units Sold (%)'].min():.2f}%",
            delta=df_rekap.loc[df_rekap['MAPE Units Sold (%)'].idxmin(), 'Kategori'])
col4.metric("🏆 Best MAPE Inventory",
            f"{df_rekap['MAPE Inventory (%)'].min():.2f}%",
            delta=df_rekap.loc[df_rekap['MAPE Inventory (%)'].idxmin(), 'Kategori'])

st.divider()

# ── Tab ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 Perbandingan Kategori", "🔬 Detail per Kategori", "📋 Tabel Lengkap"])

# ── Tab 1: Perbandingan ──────────────────────────────────────────────────────
with tab1:
    col_bar, col_radar = st.columns(2)

    with col_bar:
        st.subheader("Bar Chart MAPE")
        st.plotly_chart(mape_bar_chart(df_rekap), use_container_width=True)

    with col_radar:
        st.subheader("Radar Chart")
        st.plotly_chart(category_comparison_chart(df_rekap), use_container_width=True)

    # Heatmap MAE
    st.subheader("Heatmap Metrik Evaluasi")
    metrics_cols = ["MAE Units Sold", "MAPE Units Sold (%)", "MAE Inventory", "MAPE Inventory (%)"]
    heat_data    = df_rekap.set_index("Kategori")[metrics_cols]

    # Normalize per kolom untuk warna
    heat_norm = (heat_data - heat_data.min()) / (heat_data.max() - heat_data.min() + 1e-8)

    fig_heat = go.Figure(go.Heatmap(
        z=heat_norm.values,
        x=metrics_cols,
        y=heat_data.index.tolist(),
        colorscale="RdYlGn_r",
        text=heat_data.values.round(2),
        texttemplate="%{text}",
        textfont={"size": 13},
        showscale=True,
    ))
    fig_heat.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#FAFAFA"),
        height=280,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_heat, use_container_width=True)
    st.caption("Warna merah = nilai lebih buruk (relatif), hijau = lebih baik")


# ── Tab 2: Detail per Kategori ───────────────────────────────────────────────
with tab2:
    sel_cat = st.selectbox(
        "Pilih kategori:",
        list(CATEGORY_MAP.values()),
        key="eval_cat_select"
    )
    cat_id = [k for k, v in CATEGORY_MAP.items() if v == sel_cat][0]

    # Row data
    row = df_rekap[df_rekap["Kategori"] == sel_cat].iloc[0]

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("MAE Units Sold",       f"{row['MAE Units Sold']:,.2f}")
    mc2.metric("MAPE Units Sold",      f"{row['MAPE Units Sold (%)']:.2f}%")
    mc3.metric("MAE Inventory",        f"{row['MAE Inventory']:,.2f}")
    mc4.metric("MAPE Inventory",       f"{row['MAPE Inventory (%)']:.2f}%")

    st.divider()

    # Plot gambar evaluasi (disimpan saat training)
    plot_path = os.path.join("models", f"plot_cat{cat_id}.png")
    if os.path.exists(plot_path):
        st.image(plot_path, caption=f"Hasil Evaluasi: {sel_cat}", use_container_width=True)
    else:
        st.info("Plot evaluasi tidak tersedia. Jalankan ulang notebook untuk generate plot.")

    # Interpretasi
    st.subheader("📝 Interpretasi")
    mape_us  = row['MAPE Units Sold (%)']
    mape_inv = row['MAPE Inventory (%)']

    def mape_label(v):
        if v < 20:   return ("🟢 Baik",   "Model cukup akurat untuk kebutuhan operasional.")
        if v < 25:   return ("🟡 Cukup",  "Performa cukup, pertimbangkan hyperparameter tuning.")
        return              ("🔴 Kurang", "MAPE cukup tinggi. Pertimbangkan fitur tambahan atau arsitektur lebih dalam.")

    lbl_us,  msg_us  = mape_label(mape_us)
    lbl_inv, msg_inv = mape_label(mape_inv)

    col_i1, col_i2 = st.columns(2)
    with col_i1:
        st.markdown(f"**Units Sold:** {lbl_us}")
        st.write(msg_us)
    with col_i2:
        st.markdown(f"**Inventory Level:** {lbl_inv}")
        st.write(msg_inv)


# ── Tab 3: Tabel Lengkap ─────────────────────────────────────────────────────
with tab3:
    st.subheader("Tabel Rekap Semua Kategori")

    def color_mape(val):
        if isinstance(val, float):
            if val < 20:  return "color: #2ECC71; font-weight: bold"
            if val < 25:  return "color: #F1C40F; font-weight: bold"
            return              "color: #FF6B6B; font-weight: bold"
        return ""

    styled = (
        df_rekap.style
        .applymap(color_mape, subset=["MAPE Units Sold (%)", "MAPE Inventory (%)"])
        .format({
            "MAE Units Sold":       "{:,.2f}",
            "MAPE Units Sold (%)":  "{:.2f}%",
            "MAE Inventory":        "{:,.2f}",
            "MAPE Inventory (%)":   "{:.2f}%",
        })
        .set_properties(**{"background-color": "#1C1E2A", "border-color": "#2E3148"})
        .highlight_min(subset=["MAPE Units Sold (%)", "MAPE Inventory (%)"],
                       color="#1a4731")
        .highlight_max(subset=["MAPE Units Sold (%)", "MAPE Inventory (%)"],
                       color="#4a1a1a")
    )

    st.dataframe(styled, use_container_width=True)

    csv = df_rekap.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Rekap CSV",
        data=csv,
        file_name="rekap_evaluasi_model.csv",
        mime="text/csv",
    )

    st.caption("🟢 Min (terbaik)  |  🔴 Max (terburuk)  dalam kolom MAPE")
