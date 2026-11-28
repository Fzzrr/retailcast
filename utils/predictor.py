"""
utils/predictor.py
Logika prediksi masa depan menggunakan model LSTM yang sudah dilatih.
"""
import numpy as np
import pandas as pd
from typing import Dict, Any


def forecast_future(
    model,
    scaler,
    last_window: np.ndarray,
    n_days: int,
    feature_cols: list,
) -> pd.DataFrame:
    """
    Prediksi n_days ke depan secara autoregressive (rolling forecast).

    Parameters
    ----------
    model       : Keras model sudah diload
    scaler      : MinMaxScaler sudah difit
    last_window : array (WINDOW_SIZE, n_features) — data 30 hari terakhir (scaled)
    n_days      : jumlah hari yang ingin diprediksi
    feature_cols: nama kolom fitur

    Returns
    -------
    pd.DataFrame dengan kolom units_sold_pred dan inventory_pred
    """
    current_window = last_window.copy()  # (30, 6)
    preds_scaled   = []

    for _ in range(n_days):
        x    = current_window[np.newaxis, :, :].astype("float32")  # (1, 30, 6)
        # predict_on_batch jauh lebih cepat daripada predict() untuk 1 sampel per langkah
        pred = np.asarray(model.predict_on_batch(x))[0]          # (2,)
        preds_scaled.append(pred)

        # Geser window: buang baris pertama, tambah baris baru
        new_row      = current_window[-1].copy()
        new_row[0:2] = pred
        current_window = np.vstack([current_window[1:], new_row])

    preds_scaled = np.array(preds_scaled)             # (n_days, 2)

    # Inverse transform
    dummy          = np.zeros((len(preds_scaled), len(feature_cols)))
    dummy[:, 0:2]  = preds_scaled
    preds_actual   = np.maximum(scaler.inverse_transform(dummy)[:, 0:2], 0)

    return pd.DataFrame({
        "units_sold_pred":  preds_actual[:, 0].round(0).astype(int),
        "inventory_pred":   preds_actual[:, 1].round(0).astype(int),
    })


def compute_reorder_alert(df_forecast: pd.DataFrame, safety_stock: int = 500) -> pd.DataFrame:
    """
    Tambah kolom status reorder berdasarkan safety stock.

    Returns df_forecast dengan kolom tambahan:
    - reorder_needed : bool
    - status         : str label untuk display
    """
    df = df_forecast.copy()
    df["reorder_needed"] = df["inventory_pred"] < safety_stock
    df["status"] = df["reorder_needed"].map(
        {True: "⚠️ Perlu Reorder", False: "✅ Aman"}
    )
    return df


def get_summary_stats(df_forecast: pd.DataFrame) -> Dict[str, Any]:
    """Hitung statistik ringkasan dari hasil forecast."""
    return {
        "total_units_sold":    int(df_forecast["units_sold_pred"].sum()),
        "avg_units_sold":      float(df_forecast["units_sold_pred"].mean()),
        "avg_inventory":       float(df_forecast["inventory_pred"].mean()),
        "min_inventory":       int(df_forecast["inventory_pred"].min()),
        "max_inventory":       int(df_forecast["inventory_pred"].max()),
        "reorder_days":        int(df_forecast.get("reorder_needed", pd.Series([False])).sum()),
    }
