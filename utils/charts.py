"""
utils/charts.py
Kumpulan fungsi visualisasi berbasis Plotly untuk Streamlit.
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

# ── Palet warna konsisten ────────────────────────────────────────────────────
BLUE    = "#4F8BF9"
SALMON  = "#FF6B6B"
GREEN   = "#2ECC71"
YELLOW  = "#F1C40F"
PURPLE  = "#9B59B6"
PALETTE = [BLUE, SALMON, GREEN, YELLOW, PURPLE]

LAYOUT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#FAFAFA", size=12),
    margin=dict(l=10, r=10, t=40, b=10),
)


def forecast_chart(
    dates: pd.DatetimeIndex,
    units_sold: np.ndarray,
    inventory: np.ndarray,
    reorder_threshold: int = None,
) -> go.Figure:
    """
    Dual-axis chart: Units Sold (bar) + Inventory Level (line).
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        subplot_titles=("📦 Prediksi Units Sold", "🏭 Prediksi Inventory Level"),
        vertical_spacing=0.12,
    )

    # Units Sold — bar
    fig.add_trace(
        go.Bar(x=dates, y=units_sold, name="Units Sold",
               marker_color=BLUE, opacity=0.85),
        row=1, col=1,
    )

    # Inventory — area
    fig.add_trace(
        go.Scatter(x=dates, y=inventory, name="Inventory Level",
                   fill="tozeroy", fillcolor=f"rgba(255,107,107,0.25)",
                   line=dict(color=SALMON, width=2)),
        row=2, col=1,
    )

    # Garis safety stock
    if reorder_threshold is not None:
        fig.add_hline(
            y=reorder_threshold, row=2, col=1,
            line=dict(color=YELLOW, dash="dash", width=1.5),
            annotation_text=f"Safety Stock ({reorder_threshold:,})",
            annotation_font_color=YELLOW,
        )

    fig.update_layout(
        **LAYOUT_BASE,
        height=480,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
    return fig


def mape_bar_chart(df_rekap: pd.DataFrame) -> go.Figure:
    """Grouped bar chart MAPE Units Sold vs Inventory per kategori."""
    fig = go.Figure()

    fig.add_trace(go.Bar(
        name="MAPE Units Sold (%)",
        x=df_rekap["Kategori"],
        y=df_rekap["MAPE Units Sold (%)"],
        marker_color=BLUE,
        text=df_rekap["MAPE Units Sold (%)"].apply(lambda v: f"{v:.1f}%"),
        textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="MAPE Inventory (%)",
        x=df_rekap["Kategori"],
        y=df_rekap["MAPE Inventory (%)"],
        marker_color=SALMON,
        text=df_rekap["MAPE Inventory (%)"].apply(lambda v: f"{v:.1f}%"),
        textposition="outside",
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        barmode="group",
        height=350,
        title="MAPE per Kategori",
        yaxis_title="MAPE (%)",
        xaxis_title="Kategori",
    )
    return fig


def training_loss_chart(history_data: dict) -> go.Figure:
    """Line chart training vs validation loss."""
    epochs = list(range(1, len(history_data["loss"]) + 1))
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=epochs, y=history_data["loss"],
        mode="lines", name="Train Loss",
        line=dict(color=BLUE, width=2),
    ))
    fig.add_trace(go.Scatter(
        x=epochs, y=history_data["val_loss"],
        mode="lines", name="Val Loss",
        line=dict(color=SALMON, width=2, dash="dash"),
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        height=300,
        title="Training Curve (MSE Loss)",
        xaxis_title="Epoch",
        yaxis_title="Loss",
    )
    return fig


def inventory_gauge(current: int, safety_stock: int, max_capacity: int = None) -> go.Figure:
    """Gauge chart untuk level inventory saat ini."""
    if max_capacity is None:
        max_capacity = max(current * 2, safety_stock * 3)

    color = GREEN if current >= safety_stock else SALMON

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=current,
        delta={"reference": safety_stock, "valueformat": ",d"},
        title={"text": "Min Inventory Prediksi", "font": {"color": "#FAFAFA"}},
        gauge={
            "axis": {"range": [0, max_capacity],
                     "tickcolor": "#FAFAFA"},
            "bar":  {"color": color},
            "bgcolor": "rgba(0,0,0,0)",
            "threshold": {
                "line": {"color": YELLOW, "width": 3},
                "thickness": 0.75,
                "value": safety_stock,
            },
            "steps": [
                {"range": [0, safety_stock],          "color": "rgba(255,107,107,0.15)"},
                {"range": [safety_stock, max_capacity],"color": "rgba(46,204,113,0.10)"},
            ],
        },
        number={"valueformat": ",d", "font": {"color": "#FAFAFA"}},
    ))
    fig.update_layout(
        **LAYOUT_BASE,
        height=250,
    )
    return fig


def category_comparison_chart(df_rekap: pd.DataFrame) -> go.Figure:
    """Radar chart perbandingan performa semua kategori."""
    categories = list(df_rekap["Kategori"]) + [df_rekap["Kategori"].iloc[0]]

    fig = go.Figure()
    metrics = {
        "MAPE Units Sold (%)": BLUE,
        "MAPE Inventory (%)":  SALMON,
    }

    for metric, color in metrics.items():
        values = list(df_rekap[metric]) + [df_rekap[metric].iloc[0]]
        fig.add_trace(go.Scatterpolar(
            r=values, theta=categories,
            fill="toself", name=metric,
            line_color=color,
            fillcolor=color.replace(")", ", 0.15)").replace("rgb", "rgba")
            if color.startswith("rgb") else color,
        ))

    fig.update_layout(
        **LAYOUT_BASE,
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, gridcolor="rgba(255,255,255,0.1)"),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
        ),
        height=350,
        title="Perbandingan MAPE per Kategori (Radar)",
    )
    return fig
