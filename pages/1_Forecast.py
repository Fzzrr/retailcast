"""
pages/1_Forecast.py
Halaman utama forecasting: pilih kategori, periode, safety stock → tampilkan prediksi.
"""
import streamlit as st
import pandas as pd
import numpy as np

from utils.model_loader import load_all
from utils.predictor import forecast_future, compute_reorder_alert, get_summary_stats
from utils.charts import forecast_chart, inventory_gauge

st.set_page_config(page_title="Forecast — RetailCast", page_icon="📈", layout="wide")

st.markdown("""
<style>
    [data-testid="stMetric"] {
        background:#1C1E2A; border:1px solid #2E3148; border-radius:12px; padding:16px;
    }
</style>
""", unsafe_allow_html=True)


# ── Load model ───────────────────────────────────────────────────────────────
meta, models, scalers = load_all()
CATEGORY_MAP  = meta["category_map"]
FEATURE_COLS  = meta["feature_cols"]
WINDOW_SIZE   = meta["window_size"]


# ── Sidebar — Parameter ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Parameter Forecast")
    st.divider()

    cat_name = st.selectbox(
        "🏷️ Kategori Produk",
        options=list(CATEGORY_MAP.values()),
        help="Pilih kategori produk yang ingin diprediksi"
    )
    cat_id = [k for k, v in CATEGORY_MAP.items() if v == cat_name][0]

    n_days = st.slider(
        "📅 Jumlah Hari Ke Depan",
        min_value=7, max_value=180, value=30, step=7,
        help="Berapa hari ke depan yang ingin diprediksi"
    )

    safety_stock = st.number_input(
        "🛡️ Safety Stock (unit)",
        min_value=0, max_value=50000, value=1000, step=100,
        help="Batas minimum inventory sebelum reorder alert"
    )

    st.divider()
    run_btn = st.button("🚀 Jalankan Forecast", type="primary", use_container_width=True)


# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("# 📈 Forecast Inventory")
st.markdown(f"Prediksi **{n_days} hari** ke depan untuk kategori **{cat_name}** "
            f"(mulai {(pd.to_datetime(meta['last_date']) + pd.Timedelta(days=1)).date()})")
st.divider()

# ── State management ─────────────────────────────────────────────────────────
if "forecast_result" not in st.session_state:
    st.session_state.forecast_result = None
if "forecast_params" not in st.session_state:
    st.session_state.forecast_params = {}

if run_btn:
    with st.spinner(f"⏳ Menghitung prediksi {n_days} hari untuk {cat_name}..."):
        model       = models[cat_id]
        scaler      = scalers[cat_id]
        last_window = meta["last_windows"][cat_id]

        df_pred = forecast_future(model, scaler, last_window, n_days, FEATURE_COLS)
        df_pred = compute_reorder_alert(df_pred, safety_stock)

        last_date = pd.to_datetime(meta["last_date"])
        df_pred["Tanggal"] = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=n_days
        )
        df_pred = df_pred.set_index("Tanggal")

        st.session_state.forecast_result = df_pred
        st.session_state.forecast_params = {
            "cat_name":      cat_name,
            "n_days":        n_days,
            "safety_stock":  safety_stock,
        }
    st.success("✅ Forecast berhasil!")


# ── Tampilkan hasil ───────────────────────────────────────────────────────────
if st.session_state.forecast_result is not None:
    df_pred      = st.session_state.forecast_result
    params       = st.session_state.forecast_params

    # Hasil yang tampil berasal dari run terakhir; beri tahu jika sidebar sudah diubah
    if (params["cat_name"], params["n_days"], params["safety_stock"]) != (cat_name, n_days, safety_stock):
        st.warning(
            f"Hasil di bawah masih untuk **{params['cat_name']}**, **{params['n_days']} hari**, "
            f"safety stock **{params['safety_stock']:,}**. Klik **🚀 Jalankan Forecast** "
            "untuk memperbarui sesuai parameter baru."
        )

    safety_stock = params["safety_stock"]
    stats        = get_summary_stats(df_pred)

    # KPI Metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("📦 Total Units Sold",   f"{stats['total_units_sold']:,}")
    c2.metric("📊 Avg Units/Hari",     f"{stats['avg_units_sold']:,.0f}")
    c3.metric("🏭 Avg Inventory",      f"{stats['avg_inventory']:,.0f}")
    c4.metric("⬇️ Min Inventory",      f"{stats['min_inventory']:,}",
              delta=f"{stats['min_inventory'] - safety_stock:+,} vs safety stock",
              delta_color="normal")
    c5.metric("⚠️ Hari Reorder",       f"{stats['reorder_days']} hari")

    st.divider()

    # Chart + Gauge
    col_chart, col_gauge = st.columns([3, 1])

    with col_chart:
        fig = forecast_chart(
            dates=df_pred.index,
            units_sold=df_pred["units_sold_pred"].values,
            inventory=df_pred["inventory_pred"].values,
            reorder_threshold=safety_stock,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_gauge:
        st.markdown("#### 🎯 Min Inventory")
        gauge_fig = inventory_gauge(
            current=stats["min_inventory"],
            safety_stock=safety_stock,
        )
        st.plotly_chart(gauge_fig, use_container_width=True)

        # Reorder summary
        if stats["reorder_days"] > 0:
            st.error(f"⚠️ **{stats['reorder_days']} hari** inventory di bawah safety stock!")
        else:
            st.success("✅ Inventory aman sepanjang periode forecast")

    st.divider()

    # Tabel Detail
    st.subheader("📋 Tabel Prediksi Lengkap")

    display_df = df_pred[["units_sold_pred", "inventory_pred", "status"]].copy()
    display_df.columns = ["Units Sold (pred)", "Inventory Level (pred)", "Status"]
    display_df.index   = display_df.index.strftime("%Y-%m-%d")

    def highlight_reorder(row):
        if "Perlu Reorder" in str(row["Status"]):
            return ["background-color: rgba(255,107,107,0.15)"] * len(row)
        return [""] * len(row)

    styled_table = (
        display_df.style
        .apply(highlight_reorder, axis=1)
        .format({"Units Sold (pred)": "{:,}", "Inventory Level (pred)": "{:,}"})
    )
    st.dataframe(styled_table, use_container_width=True, height=350)

    # Download
    st.divider()
    col_dl1, col_dl2, _ = st.columns([1, 1, 2])

    csv = df_pred.reset_index().to_csv(index=False).encode("utf-8")
    col_dl1.download_button(
        "⬇️ Download CSV",
        data=csv,
        file_name=f"forecast_{params['cat_name']}_{params['n_days']}hari.csv",
        mime="text/csv",
        use_container_width=True,
    )

    json_data = df_pred.reset_index().to_json(orient="records", date_format="iso").encode("utf-8")
    col_dl2.download_button(
        "⬇️ Download JSON",
        data=json_data,
        file_name=f"forecast_{params['cat_name']}_{params['n_days']}hari.json",
        mime="application/json",
        use_container_width=True,
    )

else:
    # Placeholder saat belum run
    st.info("👈 Atur parameter di sidebar, lalu klik **Jalankan Forecast**")

    col_info1, col_info2 = st.columns(2)
    with col_info1:
        st.markdown("""
        **📌 Cara Penggunaan:**
        1. Pilih **Kategori Produk** dari dropdown
        2. Tentukan **Jumlah Hari** yang ingin diprediksi
        3. Set **Safety Stock** sebagai batas minimum
        4. Klik tombol **🚀 Jalankan Forecast**
        """)
    with col_info2:
        st.markdown("""
        **📊 Output yang dihasilkan:**
        - Chart prediksi Units Sold & Inventory Level
        - Gauge indicator level minimum inventory
        - Alert reorder otomatis
        - Tabel lengkap + download CSV/JSON
        """)
