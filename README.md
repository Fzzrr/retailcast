# 🏪 RetailCast — Retail Inventory Forecasting System

Sistem prediksi **Units Sold** dan **Inventory Level** berbasis LSTM, dibangun dengan Streamlit.

---

## 📁 Struktur Project

```
retail_forecast/
├── app.py                      ← Entry point (Dashboard)
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml             ← Dark theme config
│
├── pages/
│   ├── 1_Forecast.py           ← Prediksi masa depan
│   ├── 2_Evaluasi.py           ← Evaluasi performa model
│   ├── 3_Data_Explorer.py      ← Eksplorasi data historis
│   └── 4_Tentang.py            ← Info model & pipeline
│
├── utils/
│   ├── __init__.py
│   ├── model_loader.py         ← Load & cache model
│   ├── predictor.py            ← Logika rolling forecast
│   └── charts.py               ← Visualisasi Plotly
│
└── models/                     ← ⚠️ Isi dari notebook training
    ├── model_cat{0-4}.keras
    ├── scaler_cat{0-4}.pkl
    ├── le_*.pkl
    └── metadata.pkl
```

---

## 🚀 Cara Setup & Menjalankan

### 1. Siapkan Model

Jalankan `notebook_2_improved.ipynb` di Google Colab atau lokal hingga semua cell selesai.
Setelah training, folder `models/` akan terisi otomatis. Salin folder tersebut ke direktori project ini.

### 2. Install Dependency

> ⚠️ Gunakan **Python 3.10 – 3.12** (disarankan 3.11). TensorFlow belum mendukung Python 3.13+/3.14.
> Versi `keras` dan `scikit-learn` di `requirements.txt` sengaja di-pin sama dengan versi saat model disimpan.

```bash
py -3.11 -m venv venv           # Windows (pakai Python launcher)
# atau: python3.11 -m venv venv  # Linux/Mac
source venv/bin/activate        # Linux/Mac
# atau: venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

### 3. Jalankan Aplikasi

```bash
streamlit run app.py
```

Buka browser di `http://localhost:8501`

---

## 📊 Fitur Aplikasi

| Halaman | Deskripsi |
|---------|-----------|
| 🏠 Dashboard | KPI ringkasan, MAPE per kategori, quick action |
| 📈 Forecast | Prediksi N hari ke depan, reorder alert, download CSV/JSON |
| 📊 Evaluasi | MAPE/MAE per kategori, heatmap, radar chart |
| 🔍 Data Explorer | Tren waktu, distribusi, korelasi, filter interaktif |
| ℹ️ Tentang | Arsitektur model, pipeline, status file |

---

## 🔬 Model

- **Arsitektur:** LSTM(64) → Dropout → LSTM(32) → Dense(2)
- **Target:** Units Sold & Inventory Level (prediksi simultan)
- **Window:** 30 hari sliding window
- **Training:** 80/20 time-based split, EarlyStopping patience=10
- **Normalisasi:** MinMaxScaler fit on train only (anti data leakage)
