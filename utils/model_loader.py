"""
utils/model_loader.py
Centralized loader untuk model LSTM, scaler, dan metadata.
Menggunakan @st.cache_resource agar hanya load sekali per session.
"""
import os
import joblib
import streamlit as st
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


@st.cache_resource(show_spinner="⏳ Memuat model... mohon tunggu")
def load_all():
    """
    Load semua artefak model:
    - metadata.pkl  : window terakhir, mapping kategori, rekap evaluasi
    - model_cat*.keras : model LSTM per kategori
    - scaler_cat*.pkl  : MinMaxScaler per kategori
    """
    try:
        from tensorflow.keras.models import load_model  # lazy import

        meta = joblib.load(os.path.join(MODEL_DIR, "metadata.pkl"))

        models = {}
        scalers = {}
        for k in meta["categories"]:
            model_path  = os.path.join(MODEL_DIR, f"model_cat{k}.keras")
            scaler_path = os.path.join(MODEL_DIR, f"scaler_cat{k}.pkl")

            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")
            if not os.path.exists(scaler_path):
                raise FileNotFoundError(f"Scaler tidak ditemukan: {scaler_path}")

            models[k]  = load_model(model_path)
            scalers[k] = joblib.load(scaler_path)

        return meta, models, scalers

    except FileNotFoundError as e:
        st.error(f"❌ File model tidak ditemukan: {e}")
        st.info("Pastikan folder `models/` sudah berisi hasil export dari notebook training.")
        st.stop()
    except Exception as e:
        st.error(f"❌ Gagal memuat model: {e}")
        st.stop()


def model_files_exist() -> bool:
    """Cek apakah semua file model tersedia."""
    required = ["metadata.pkl"]
    for f in required:
        if not os.path.exists(os.path.join(MODEL_DIR, f)):
            return False
    return True
