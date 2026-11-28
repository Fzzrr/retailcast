"""
pages/4_Tentang.py
Halaman info: arsitektur model, pipeline, cara deploy.
"""
import streamlit as st
import os
import pandas as pd
from utils.model_loader import load_all, MODEL_DIR

st.set_page_config(page_title="Tentang — RetailCast", page_icon="ℹ️", layout="wide")

meta, _, _ = load_all()

st.markdown("# ℹ️ Tentang RetailCast")
st.divider()

col_left, col_right = st.columns([3, 2])

with col_left:
    st.markdown("""
    ## 🏪 Deskripsi Sistem
    **RetailCast** adalah sistem forecasting inventory berbasis **LSTM (Long Short-Term Memory)**
    yang memprediksi dua target sekaligus:
    - **Units Sold** — jumlah unit terjual per hari
    - **Inventory Level** — level stok tersisa per hari

    Model dilatih secara terpisah per kategori produk menggunakan pendekatan
    **sliding window (30 hari)** untuk menangkap pola temporal.
    """)

    st.divider()

    st.markdown("""
    ## 🔬 Arsitektur Model LSTM

    ```
    Input(shape=(30, 6))
        │
        ▼
    LSTM(64, activation='tanh', return_sequences=True)
        │
    Dropout(0.2)
        │
        ▼
    LSTM(32, activation='tanh')
        │
    Dropout(0.2)
        │
        ▼
    Dense(2)  ← [Units Sold, Inventory Level]
    ```

    - **Optimizer:** Adam
    - **Loss:** Mean Squared Error (MSE)
    - **Callbacks:** EarlyStopping (patience=10) + ReduceLROnPlateau
    - **Max Epochs:** 100 (berhenti otomatis)
    """)

    st.divider()

    st.markdown("""
    ## 📊 Fitur Input (6 Fitur)

    | Fitur | Tipe | Keterangan |
    |-------|------|------------|
    | Units Sold | Numerik | Total unit terjual per hari per kategori |
    | Inventory Level | Numerik | Total stok tersedia |
    | Units Ordered | Numerik | Total unit dipesan ke supplier |
    | Price | Numerik | Total harga (sum semua produk) |
    | Holiday/Promotion | Biner | 1 = ada promo/hari libur |
    | Seasonality | Kategorikal (encoded) | Musim saat ini |
    """)

    st.divider()

    st.markdown("""
    ## 🔄 Pipeline End-to-End

    ```
    Dataset CSV (Kaggle)
        │
        ▼
    Preprocessing
    ├── Drop kolom: Store ID, Product ID, Region, Demand Forecast
    ├── LabelEncoder: Category, Weather Condition, Seasonality
    └── Agregasi harian per Category
        │
        ▼
    Split Train/Test (80/20, time-based)
        │
        ├── MinMaxScaler (fit on train only → anti data leakage)
        │
        ▼
    Sliding Window (WINDOW_SIZE=30)
        │
        ▼
    Training LSTM per Kategori
    ├── EarlyStopping → model terbaik disimpan
    ├── Scaler disimpan: scaler_cat{i}.pkl
    └── Model disimpan: model_cat{i}.keras
        │
        ▼
    Metadata disimpan: metadata.pkl
    ├── last_windows (30 hari terakhir per kategori)
    ├── category_map, feature_cols
    └── rekap evaluasi
        │
        ▼
    Streamlit App
    ├── Rolling forecast (autoregressive)
    ├── Reorder alert
    └── Export CSV/JSON
    ```
    """)

with col_right:
    st.markdown("## 📁 Struktur File")
    st.code("""
retail_forecast/
├── app.py                 ← Entry point
├── requirements.txt
├── .streamlit/
│   └── config.toml        ← Dark theme
│
├── pages/
│   ├── 1_Forecast.py      ← Halaman prediksi
│   ├── 2_Evaluasi.py      ← Performa model
│   ├── 3_Data_Explorer.py ← Eksplorasi data
│   └── 4_Tentang.py       ← Info ini
│
├── utils/
│   ├── __init__.py
│   ├── model_loader.py    ← Load model + cache
│   ├── predictor.py       ← Logika forecast
│   └── charts.py          ← Visualisasi Plotly
│
└── models/                ← Hasil export notebook
    ├── model_cat0.keras
    ├── model_cat1.keras
    ├── model_cat2.keras
    ├── model_cat3.keras
    ├── model_cat4.keras
    ├── scaler_cat0.pkl
    ├── scaler_cat1.pkl
    ├── scaler_cat2.pkl
    ├── scaler_cat3.pkl
    ├── scaler_cat4.pkl
    ├── le_category.pkl
    ├── le_weather.pkl
    ├── le_seasonality.pkl
    └── metadata.pkl
    """, language="text")

    st.divider()

    st.markdown("## 🚀 Cara Menjalankan")
    st.code("""
# 1. Clone / buat folder project
mkdir retail_forecast && cd retail_forecast

# 2. Buat virtual environment (Python 3.10 – 3.12)
py -3.11 -m venv venv     # Windows
python3.11 -m venv venv   # Linux/Mac
source venv/bin/activate     # Linux/Mac
venv\\Scripts\\activate      # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Pastikan folder models/ sudah terisi
#    (hasil export dari notebook training)

# 5. Jalankan aplikasi
streamlit run app.py
    """, language="bash")

    st.divider()

    st.markdown("## 📦 Versi Model")
    st.info(f"""
    - **Kategori dilatih:** {len(meta['categories'])} kategori
    - **Window Size:** {meta['window_size']} hari
    - **Data terakhir:** {meta['last_date'].date()}
    - **Fitur:** {', '.join(meta['feature_cols'])}
    """)

    # Cek file model
    st.markdown("## ✅ Status File Model")
    checks = []
    for k in meta["categories"]:
        cat_name = meta["category_map"][k]
        m_ok = os.path.exists(os.path.join(MODEL_DIR, f"model_cat{k}.keras"))
        s_ok = os.path.exists(os.path.join(MODEL_DIR, f"scaler_cat{k}.pkl"))
        checks.append({
            "Kategori": cat_name,
            "Model .keras": "✅" if m_ok else "❌",
            "Scaler .pkl":  "✅" if s_ok else "❌",
        })

    df_check = pd.DataFrame(checks)
    st.dataframe(df_check, use_container_width=True, hide_index=True)
