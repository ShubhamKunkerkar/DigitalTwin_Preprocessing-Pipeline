"""
Streamlit app: move source, change dB offset, time segment, frequency.
Run from project root:
  streamlit run app.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from inference import (
    DEFAULT_CKPT,
    DEFAULT_SOURCE,
    FREQ_BANDS_HZ,
    load_acoustic_model,
    predict_spl_grid,
    segment_to_training_time,
)
from viz_data import (
    DEFAULT_STL,
    filter_measurements,
    load_sensor_tracks,
    load_spatial_bounds,
    stl_wall_segments_2d,
)

st.set_page_config(page_title="Acoustic Digital Twin", layout="wide")
st.title("Acoustic Digital Twin — Interactive SPL")

# ── Sidebar controls ─────────────────────────────────────────────
st.sidebar.header("Model")
ckpt_path = st.sidebar.text_input("Checkpoint", DEFAULT_CKPT)
grid_res = st.sidebar.slider("Grid resolution", 30, 120, 60, step=10)

st.sidebar.header("Source")
bounds = load_spatial_bounds()
src_x = st.sidebar.slider(
    "Source X (m)",
    bounds["x_min"],
    bounds["x_max"],
    float(DEFAULT_SOURCE[0]),
)
src_y = st.sidebar.slider(
    "Source Y (m)",
    bounds["y_min"],
    bounds["y_max"],
    float(DEFAULT_SOURCE[1]),
)
source_db = st.sidebar.slider(
    "Source level offset (dB)",
    -30.0,
    30.0,
    0.0,
    0.5,
    help="Adds to predicted SPL everywhere (network has no loudness input).",
)

st.sidebar.header("Scene")
segment = st.sidebar.slider(
    "Time segment",
    1,
    bounds["segment_max"],
    1,
    help="Training uses t = segment * 60 seconds.",
)
t_sec = segment_to_training_time(segment)
st.sidebar.caption(f"Training time t = {t_sec:.0f} s (segment × 60)")

freq_hz = st.sidebar.selectbox("Frequency band (Hz)", FREQ_BANDS_HZ, index=9)

st.sidebar.header("Display")
show_measured = st.sidebar.checkbox("Overlay measured sensors", True)
room_filter = st.sidebar.multiselect(
    "Rooms to overlay",
    options=sorted(load_sensor_tracks().keys()),
    default=["B304", "B309"],
)
stl_path = st.sidebar.text_input("STL path (optional walls)", DEFAULT_STL)

# ── Load model (cached) ──────────────────────────────────────────
@st.cache_resource
def get_model(path: str):
    return load_acoustic_model(path)


try:
    net, stats, device = get_model(ckpt_path)
    st.sidebar.success(f"Model on {device}")
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

# ── Build grid ───────────────────────────────────────────────────
x_lin = np.linspace(bounds["x_min"], bounds["x_max"], grid_res)
y_lin = np.linspace(bounds["y_min"], bounds["y_max"], grid_res)

@st.cache_data(show_spinner="Predicting SPL field...")
def cached_field(
    _ckpt: str,
    sx: float,
    sy: float,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    res: int,
    t: float,
    f: float,
    db_off: float,
):
    xg = np.linspace(x0, x1, res)
    yg = np.linspace(y0, y1, res)
    z = predict_spl_grid(
        net, stats, sx, sy, xg, yg, t, f,
        source_db_offset=db_off,
        device=device,
    )
    return xg, yg, z


x_lin, y_lin, spl_z = cached_field(
    ckpt_path,
    src_x,
    src_y,
    bounds["x_min"],
    bounds["x_max"],
    bounds["y_min"],
    bounds["y_max"],
    grid_res,
    t_sec,
    float(freq_hz),
    source_db,
)

# ── Plotly figure ──────────────────────────────────────────────────
fig = go.Figure()

fig.add_trace(
    go.Heatmap(
        x=x_lin,
        y=y_lin,
        z=spl_z,
        colorscale="Turbo",
        colorbar=dict(title="SPL (dB)"),
        hovertemplate="X=%{x:.2f}<br>Y=%{y:.2f}<br>SPL=%{z:.1f} dB<extra></extra>",
    )
)

# STL walls
wall_lines = stl_wall_segments_2d(stl_path)
if wall_lines:
    for p1, p2 in wall_lines:
        fig.add_trace(
            go.Scatter(
                x=[p1[0], p2[0]],
                y=[p1[1], p2[1]],
                mode="lines",
                line=dict(color="white", width=1),
                showlegend=False,
                hoverinfo="skip",
            )
        )
else:
    st.sidebar.warning(f"No STL outline: '{stl_path}' missing or invalid.")

# Source marker
fig.add_trace(
    go.Scatter(
        x=[src_x],
        y=[src_y],
        mode="markers+text",
        marker=dict(size=14, color="red", symbol="star"),
        text=["Source"],
        textposition="top center",
        name="Source",
    )
)

# Measured sensors
if show_measured:
    tracks = load_sensor_tracks()
    for room in room_filter:
        if room not in tracks:
            continue
        sub = filter_measurements(tracks[room], segment, float(freq_hz))
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["X"],
                y=sub["Y"],
                mode="markers",
                marker=dict(size=9, symbol="circle-open", line=dict(width=2)),
                name=f"Measured {room}",
                text=[f"{v:.1f} dB" for v in sub["spl"]],
                hovertemplate="%{text}<br>X=%{x:.2f}, Y=%{y:.2f}<extra></extra>",
            )
        )

fig.update_layout(
    title=(
        f"Predicted SPL | segment={segment} (t={t_sec:.0f}s) | "
        f"{freq_hz} Hz | source offset {source_db:+.1f} dB"
    ),
    xaxis_title="X (m)",
    yaxis_title="Y (m)",
    yaxis_scaleanchor="x",
    yaxis_scaleratio=1,
    height=700,
    template="plotly_dark",
)

col1, col2 = st.columns([3, 1])
with col1:
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Summary")
    st.write(f"**Source:** ({src_x:.2f}, {src_y:.2f})")
    st.write(f"**SPL range:** {spl_z.min():.1f} – {spl_z.max():.1f} dB")
    st.write(f"**Grid:** {grid_res}×{grid_res} = {grid_res**2} points")
    st.caption(
        "Training source was (20, 0). Accuracy away from that point depends on PDE generalization."
    )

# Point query
st.subheader("Probe a location")
pc1, pc2, pc3 = st.columns(3)
probe_x = pc1.number_input("Probe X", value=float(src_x))
probe_y = pc2.number_input("Probe Y", value=float(src_y))
if pc3.button("Predict at probe"):
    from inference import predict_spl_at_points
    spl_pt = predict_spl_at_points(
        net, stats, src_x, src_y,
        np.array([probe_x]), np.array([probe_y]),
        t_sec, float(freq_hz), source_db, device=device,
    )[0]
    st.success(f"SPL at probe = {spl_pt:.2f} dB")