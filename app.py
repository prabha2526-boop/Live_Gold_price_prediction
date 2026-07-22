import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


DATA_CSV = Path("prophet_chart_data_aed.csv")
METRICS_JSON = Path("prophet_best_model.json")


def load_metrics() -> dict:
    if not METRICS_JSON.exists():
        return {}
    with METRICS_JSON.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_chart_data() -> pd.DataFrame:
    if not DATA_CSV.exists():
        return pd.DataFrame(columns=["Date", "Train", "Test", "Forecast"])
    df = pd.read_csv(DATA_CSV)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def build_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Train"],
            mode="lines",
            name="Train (80%)",
            line=dict(color="#1f77b4", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Test"],
            mode="lines",
            name="Test (20%)",
            line=dict(color="#d62728", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Forecast"],
            mode="lines",
            name="Forecast (1 Year)",
            line=dict(color="#2ca02c", width=2),
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=560,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis_title="Date",
        yaxis_title="AED per gram",
    )
    return fig


def main() -> None:
    st.set_page_config(page_title="Live Gold Price Prediction", layout="wide")
    st.title("Live Gold Price Prediction (AED/gram)")

    metrics = load_metrics()
    df = load_chart_data()

    selected_model = str(metrics.get("selected_model", "unknown")).replace("_", " ").upper()
    rmse_value = metrics.get("selected_model_rmse", metrics.get("best_rmse"))
    rmse_text = f"{rmse_value:.4f}" if isinstance(rmse_value, (float, int)) else "N/A"

    c1, c2, c3 = st.columns(3)
    c1.metric("Selected Model", selected_model)
    c2.metric("RMSE", rmse_text)
    c3.metric("Rows", str(len(df)))

    if df.empty:
        st.error("Data file not found. Run training first to generate prophet_chart_data_aed.csv")
        return

    fig = build_chart(df)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Model Metrics JSON"):
        st.json(metrics)


if __name__ == "__main__":
    main()
