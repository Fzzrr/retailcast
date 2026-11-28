"""
pages/3_Data_Explorer.py
Eksplorasi dataset historis: tren penjualan, distribusi, filter interaktif.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Data Explorer — RetailCast", page_icon="🔍", layout="wide")

LAYOUT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#FAFAFA", size=12),
    margin=dict(l=10, r=10, t=40, b=10),
)

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("# 🔍 Data Explorer")
st.markdown("Eksplorasi data historis retail store inventory.")
st.divider()

# ── Upload atau demo ─────────────────────────────────────────────────────────
st.subheader("📂 Sumber Data")
data_source = st.radio(
    "Pilih sumber data:",
    ["Upload file CSV", "Gunakan data demo (sample)"],
    horizontal=True,
)

df = None

if data_source == "Upload file CSV":
    uploaded = st.file_uploader(
        "Upload `retail_store_inventory.csv`",
        type=["csv"],
        help="File CSV dari dataset Kaggle Retail Store Inventory Forecasting"
    )
    if uploaded:
        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"❌ Gagal membaca CSV: {e}")
            st.stop()

        required_cols = {"Date", "Category", "Units Sold", "Inventory Level"}
        missing = required_cols - set(df.columns)
        if missing:
            st.error(f"❌ Kolom wajib tidak ditemukan: {', '.join(sorted(missing))}")
            st.stop()

        st.success(f"✅ File dimuat: {df.shape[0]:,} baris × {df.shape[1]} kolom")
    else:
        st.info("👆 Upload file CSV untuk mulai eksplorasi")
        st.stop()

else:
    # Generate data demo
    @st.cache_data
    def make_demo_data():
        np.random.seed(42)
        n = 2000
        dates      = pd.date_range("2022-01-01", periods=n // 5)
        categories = ["Electronics", "Groceries", "Clothing", "Toys", "Sports"]
        seasons    = ["Spring", "Summer", "Autumn", "Winter"]
        weathers   = ["Sunny", "Rainy", "Cloudy", "Snowy"]

        rows = []
        for cat in categories:
            for d in dates:
                base_sold = {"Electronics": 80, "Groceries": 200, "Clothing": 120,
                             "Toys": 90, "Sports": 60}[cat]
                rows.append({
                    "Date":               str(d.date()),
                    "Category":           cat,
                    "Units Sold":         max(0, int(np.random.normal(base_sold, base_sold * 0.3))),
                    "Inventory Level":    np.random.randint(100, 500),
                    "Units Ordered":      np.random.randint(20, 200),
                    "Price":              round(np.random.uniform(10, 100), 2),
                    "Discount":           np.random.choice([0, 5, 10, 15, 20]),
                    "Weather Condition":  np.random.choice(weathers),
                    "Holiday/Promotion":  np.random.choice([0, 1]),
                    "Seasonality":        np.random.choice(seasons),
                    "Competitor Pricing": round(np.random.uniform(8, 110), 2),
                })
        return pd.DataFrame(rows)

    df = make_demo_data()
    st.info("ℹ️ Menggunakan data demo acak. Upload file asli untuk eksplorasi nyata.")

# ── Preprocessing ─────────────────────────────────────────────────────────────
df["Date"] = pd.to_datetime(df["Date"])

# ── Filter Sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔧 Filter Data")
    st.divider()

    # Filter kategori
    all_cats = sorted(df["Category"].unique())
    sel_cats = st.multiselect("Kategori", all_cats, default=all_cats)

    # Filter tanggal
    min_d = df["Date"].min().date()
    max_d = df["Date"].max().date()
    date_range = st.date_input("Rentang Tanggal", value=(min_d, max_d),
                                min_value=min_d, max_value=max_d)

    # Filter musim
    if "Seasonality" in df.columns:
        all_seasons = sorted(df["Seasonality"].unique())
        sel_seasons = st.multiselect("Musim", all_seasons, default=all_seasons)
    else:
        sel_seasons = None

    st.divider()
    st.caption(f"Total data: {len(df):,} baris")

# ── Apply filter ─────────────────────────────────────────────────────────────
df_f = df[df["Category"].isin(sel_cats)]
if len(date_range) == 2:
    df_f = df_f[(df_f["Date"].dt.date >= date_range[0]) &
                (df_f["Date"].dt.date <= date_range[1])]
if sel_seasons and "Seasonality" in df.columns:
    df_f = df_f[df_f["Seasonality"].isin(sel_seasons)]

st.caption(f"Data setelah filter: **{len(df_f):,} baris**")
st.divider()

if df_f.empty:
    st.warning("⚠️ Tidak ada data yang cocok dengan filter. Ubah filter di sidebar.")
    st.stop()

# ── Tab ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Tren Waktu", "📊 Distribusi", "🔥 Korelasi", "🗃️ Data Mentah"
])

# ── Tab 1: Tren Waktu ────────────────────────────────────────────────────────
with tab1:
    agg_by = st.selectbox("Agregasi:", ["Harian", "Mingguan", "Bulanan"], key="agg_trend")
    freq_map = {"Harian": "D", "Mingguan": "W", "Bulanan": "ME"}
    freq = freq_map[agg_by]

    metric_trend = st.radio("Metrik:", ["Units Sold", "Inventory Level"], horizontal=True)

    trend = (df_f.groupby(["Date", "Category"])[metric_trend]
             .sum()
             .reset_index()
             .set_index("Date")
             .groupby("Category")
             .resample(freq)[metric_trend]
             .sum()
             .reset_index())

    fig_trend = px.line(
        trend, x="Date", y=metric_trend, color="Category",
        title=f"Tren {metric_trend} ({agg_by})",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig_trend.update_layout(**LAYOUT_BASE, height=400)
    fig_trend.update_traces(line_width=1.8)
    st.plotly_chart(fig_trend, use_container_width=True)

    # Rolling avg
    st.subheader("Moving Average (7-hari)")
    ma_data = (df_f.groupby("Date")[metric_trend].sum()
               .rolling(7).mean().dropna().reset_index())
    ma_data.columns = ["Date", "MA_7"]

    raw_agg = df_f.groupby("Date")[metric_trend].sum().reset_index()

    fig_ma = go.Figure()
    fig_ma.add_trace(go.Scatter(x=raw_agg["Date"], y=raw_agg[metric_trend],
                                 name="Aktual", opacity=0.4,
                                 line=dict(color="#4F8BF9", width=1)))
    fig_ma.add_trace(go.Scatter(x=ma_data["Date"], y=ma_data["MA_7"],
                                 name="MA 7-hari", line=dict(color="#FF6B6B", width=2)))
    fig_ma.update_layout(**LAYOUT_BASE, height=300,
                          yaxis_title=metric_trend, xaxis_title="Tanggal")
    st.plotly_chart(fig_ma, use_container_width=True)


# ── Tab 2: Distribusi ────────────────────────────────────────────────────────
with tab2:
    col_a, col_b = st.columns(2)

    with col_a:
        fig_hist = px.histogram(
            df_f, x="Units Sold", color="Category",
            title="Distribusi Units Sold",
            nbins=50, barmode="overlay", opacity=0.7,
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_hist.update_layout(**LAYOUT_BASE, height=350)
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_b:
        fig_box = px.box(
            df_f, x="Category", y="Units Sold",
            title="Boxplot Units Sold per Kategori",
            color="Category",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_box.update_layout(**LAYOUT_BASE, height=350)
        st.plotly_chart(fig_box, use_container_width=True)

    # Pie chart per kategori
    cat_total = df_f.groupby("Category")["Units Sold"].sum().reset_index()
    fig_pie = px.pie(
        cat_total, values="Units Sold", names="Category",
        title="Proporsi Total Penjualan per Kategori",
        hole=0.4,
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig_pie.update_layout(**LAYOUT_BASE, height=350)
    st.plotly_chart(fig_pie, use_container_width=True)

    # Seasonality breakdown
    if "Seasonality" in df_f.columns:
        st.subheader("Penjualan per Musim")
        season_df = df_f.groupby(["Seasonality", "Category"])["Units Sold"].mean().reset_index()
        fig_season = px.bar(
            season_df, x="Seasonality", y="Units Sold", color="Category",
            barmode="group", title="Rata-rata Units Sold per Musim",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_season.update_layout(**LAYOUT_BASE, height=350)
        st.plotly_chart(fig_season, use_container_width=True)


# ── Tab 3: Korelasi ──────────────────────────────────────────────────────────
with tab3:
    num_cols = ["Units Sold", "Inventory Level", "Units Ordered",
                "Price", "Discount", "Competitor Pricing"]
    num_cols = [c for c in num_cols if c in df_f.columns]

    corr = df_f[num_cols].corr()

    fig_corr = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale="RdBu",
        zmid=0,
        text=corr.values.round(2),
        texttemplate="%{text}",
        textfont={"size": 11},
    ))
    fig_corr.update_layout(
        **LAYOUT_BASE,
        title="Heatmap Korelasi Fitur Numerik",
        height=450,
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    # Scatter interaktif
    st.subheader("Scatter Plot Interaktif")
    sc1, sc2 = st.columns(2)
    x_col = sc1.selectbox("Sumbu X", num_cols, index=0)
    y_col = sc2.selectbox("Sumbu Y", num_cols, index=1)

    fig_sc = px.scatter(
        df_f.sample(min(2000, len(df_f))), x=x_col, y=y_col,
        color="Category", opacity=0.6,
        title=f"{x_col} vs {y_col}",
        trendline="ols",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig_sc.update_layout(**LAYOUT_BASE, height=400)
    st.plotly_chart(fig_sc, use_container_width=True)


# ── Tab 4: Data Mentah ───────────────────────────────────────────────────────
with tab4:
    st.subheader("Data Mentah")
    st.dataframe(
        df_f.head(500).reset_index(drop=True),
        use_container_width=True,
        height=400,
    )
    st.caption(f"Menampilkan max 500 baris dari {len(df_f):,} baris yang terfilter.")

    csv_raw = df_f.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Data Terfilter",
        data=csv_raw,
        file_name="data_filtered.csv",
        mime="text/csv",
    )
