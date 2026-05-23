"""
Acoustic Digital Twin — Streamlit app.
Run: streamlit run app.py
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import trimesh
from physicsnemo.models.mlp.fully_connected import FullyConnected

CHECKPOINT   = "acoustic_net.pth"
DEFAULT_SRC  = (20.0, 0.0)
STL_PATH     = "Twin_006.stl"
STL_Z        = 2.6
PREPROCESSED = "Preprocessed_Datasets"
FREQ_BANDS   = [
    100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
    1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000,
    6300, 8000, 10000, 12500, 16000,
]


# ── Inference ─────────────────────────────────────────────────────────────────

@st.cache_resource
def load_model(path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}. Run train.py first.")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = FullyConnected(in_features=6, out_features=1, num_layers=6, layer_size=256)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval().to(device)
    return net, ckpt["stats"], device


def w_to_spl(w: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(w, 1e-20) * 1e6)


def predict_grid(net, stats, src_x, src_y, x_lin, y_lin, t, freq, db_offset, device):
    s = stats
    RX, RY = np.meshgrid(x_lin, y_lin)
    rx = RX.ravel().astype(np.float32)
    ry = RY.ravel().astype(np.float32)
    n  = len(rx)

    def norm(a, m, sd):
        return np.full(n, (a - m) / (sd + 1e-8), dtype=np.float32)

    inp = np.column_stack([
        norm(src_x, s["x_mean"], s["x_std"]),
        norm(src_y, s["y_mean"], s["y_std"]),
        (rx - s["x_mean"]) / (s["x_std"] + 1e-8),
        (ry - s["y_mean"]) / (s["y_std"] + 1e-8),
        norm(t,    s["t_mean"], s["t_std"]),
        norm(freq, s["f_mean"], s["f_std"]),
    ])

    with torch.no_grad():
        w_norm = net(torch.tensor(inp, device=device)).cpu().numpy().ravel()

    w = w_norm * s["w_std"] + s["w_mean"]
    return (w_to_spl(w) + db_offset).reshape(RX.shape)


# ── Data helpers ──────────────────────────────────────────────────────────────

@st.cache_data
def load_tracks():
    return {
        os.path.basename(p).replace("_track.csv", ""): pd.read_csv(p)
        for p in glob.glob(os.path.join(PREPROCESSED, "*_track.csv"))
    }


@st.cache_data
def spatial_bounds(padding=1.0):
    df = pd.concat(load_tracks().values())
    return {
        "x_min": df["X"].min() - padding, "x_max": df["X"].max() + padding,
        "y_min": df["Y"].min() - padding, "y_max": df["Y"].max() + padding,
        "seg_max": int(df["segment"].max()),
    }


def wall_lines():
    if not os.path.isfile(STL_PATH):
        return []
    try:
        mesh = trimesh.load(STL_PATH)
        segs, face_idx = trimesh.intersections.mesh_plane(
            mesh, [0, 0, 1], [0, 0, STL_Z], return_faces=True
        )
        if segs is None:
            return []
        normals = mesh.face_normals[face_idx]
        return [
            (seg[0, :2], seg[1, :2])
            for seg, n in zip(segs, normals)
            if np.linalg.norm(n[:2]) > 1e-3 and np.linalg.norm(seg[1, :2] - seg[0, :2]) > 1e-6
        ]
    except Exception:
        return []


# ── UI ────────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Acoustic Digital Twin", layout="wide")
st.title("Acoustic Digital Twin")

bounds = spatial_bounds()

with st.sidebar:
    st.header("Model")
    ckpt = st.text_input("Checkpoint", CHECKPOINT)
    res  = st.slider("Grid resolution", 30, 120, 60, 10)

    st.header("Source")
    src_x  = st.slider("Source X (m)", bounds["x_min"], bounds["x_max"], float(DEFAULT_SRC[0]))
    src_y  = st.slider("Source Y (m)", bounds["y_min"], bounds["y_max"], float(DEFAULT_SRC[1]))
    db_off = st.slider("Level offset (dB)", -30.0, 30.0, 0.0, 0.5)

    st.header("Scene")
    seg     = st.slider("Time segment", 1, bounds["seg_max"], 1)
    t_sec   = float(seg) * 60.0
    st.caption(f"t = {t_sec:.0f} s")
    freq_hz = st.selectbox("Frequency (Hz)", FREQ_BANDS, index=9)

    st.header("Overlay")
    show_meas = st.checkbox("Show measured sensors", True)
    rooms     = st.multiselect("Rooms", sorted(load_tracks().keys()), default=["B304", "B309"])

try:
    net, stats, device = load_model(ckpt)
    st.sidebar.success(f"Model loaded ({device})")
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()


@st.cache_data(show_spinner="Running inference...")
def get_field(_ckpt, sx, sy, seg, fhz, db, res, bnd):
    x_lin = np.linspace(bnd["x_min"], bnd["x_max"], res)
    y_lin = np.linspace(bnd["y_min"], bnd["y_max"], res)
    z = predict_grid(net, stats, sx, sy, x_lin, y_lin, float(seg) * 60.0, float(fhz), db, device)
    return x_lin, y_lin, z


x_lin, y_lin, spl_z = get_field(ckpt, src_x, src_y, seg, freq_hz, db_off, res, bounds)

# ── Figure ────────────────────────────────────────────────────────────────────

fig = go.Figure()

fig.add_trace(go.Heatmap(
    x=x_lin, y=y_lin, z=spl_z,
    colorscale="Turbo",
    colorbar=dict(title="SPL (dB)"),
    hovertemplate="X=%{x:.2f}<br>Y=%{y:.2f}<br>%{z:.1f} dB<extra></extra>",
))

for p1, p2 in wall_lines():
    fig.add_trace(go.Scatter(
        x=[p1[0], p2[0]], y=[p1[1], p2[1]],
        mode="lines", line=dict(color="white", width=1),
        showlegend=False, hoverinfo="skip",
    ))

fig.add_trace(go.Scatter(
    x=[src_x], y=[src_y], mode="markers+text",
    marker=dict(size=14, color="red", symbol="star"),
    text=["Source"], textposition="top center", name="Source",
))

if show_meas:
    tracks = load_tracks()
    for room in rooms:
        if room not in tracks:
            continue
        sub = tracks[room]
        sub = sub[(sub["segment"] == seg) & (sub["band"] == float(freq_hz))]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["X"], y=sub["Y"], mode="markers",
            marker=dict(size=9, symbol="circle-open", line=dict(width=2)),
            name=f"Measured {room}",
            text=[f"{v:.1f} dB" for v in sub["spl"]],
            hovertemplate="%{text}<br>X=%{x:.2f}, Y=%{y:.2f}<extra></extra>",
        ))

fig.update_layout(
    title=f"SPL | seg={seg} (t={t_sec:.0f}s) | {freq_hz} Hz | offset {db_off:+.1f} dB",
    xaxis_title="X (m)", yaxis_title="Y (m)",
    yaxis_scaleanchor="x", yaxis_scaleratio=1,
    height=700, template="plotly_dark",
)

col1, col2 = st.columns([3, 1])
with col1:
    st.plotly_chart(fig, use_container_width=True)
with col2:
    st.subheader("Summary")
    st.write(f"**Source:** ({src_x:.2f}, {src_y:.2f})")
    st.write(f"**SPL range:** {spl_z.min():.1f} – {spl_z.max():.1f} dB")
    st.write(f"**Grid:** {res}×{res} = {res**2} points")

# ── Point probe ───────────────────────────────────────────────────────────────

st.subheader("Point probe")
c1, c2, c3 = st.columns(3)
px = c1.number_input("X (m)", value=float(src_x))
py = c2.number_input("Y (m)", value=float(src_y))
if c3.button("Predict"):
    spl_pt = predict_grid(
        net, stats, src_x, src_y,
        np.array([px]), np.array([py]),
        t_sec, float(freq_hz), db_off, device,
    ).ravel()[0]
    st.success(f"SPL = {spl_pt:.2f} dB")
