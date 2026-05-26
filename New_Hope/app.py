"""
Acoustic Digital Twin — Flask Backend
Serves the 2-D slice acoustic field computed by the trained SDF-PINN.

Model inputs: (X, Y, Z, SrcX, SrcY, SrcZ, f_norm)   [7 total]
  f_norm = log-normalised frequency in [0, 1] over [FREQ_MIN, FREQ_MAX]

Air volume = OUTSIDE the mesh, clipped to bounding box.
Mesh interior is masked as NaN (solid geometry → transparent in heatmap).

Default z-slice = Z_MEAS (1.2 m) — matches the measurement plane used in training.
"""

import warnings
warnings.filterwarnings("ignore")
import threading

import os
import math
import numpy as np
import torch
import trimesh
from flask import Flask, jsonify, request, send_from_directory

from data_loader import Z_MEAS, FREQ_MIN, FREQ_MAX

app = Flask(__name__, static_folder=".")

_M = {}   # global model state
_PROXIMITY_LOCK = threading.Lock()  # rtree is NOT thread-safe


# ── Helper: distance to nearest bbox face (always ≥ 0 for points inside box) ──
def _bbox_sdf(pts, bmin, bmax):
    d_lo = pts - bmin
    d_hi = bmax - pts
    return np.minimum(d_lo, d_hi).min(axis=1)


def init():
    from physicsnemo.models.mlp.fully_connected import FullyConnected

    CKPT = "acoustic_net_3d.pth"
    STL  = "Twin_006.stl"

    if not os.path.isfile(CKPT):
        raise FileNotFoundError(f"Checkpoint not found: {CKPT} — run train.py first.")
    if not os.path.isfile(STL):
        raise FileNotFoundError(f"STL not found: {STL}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[init] Device: {device}")

    ckpt = torch.load(CKPT, map_location=device, weights_only=False)

    in_features = ckpt.get("in_features", 7)
    freq_min    = ckpt.get("freq_min",  FREQ_MIN)
    freq_max    = ckpt.get("freq_max",  FREQ_MAX)
    z_meas      = ckpt.get("z_meas",   Z_MEAS)
    n_rooms     = ckpt.get("n_rooms",  "unknown")

    net = FullyConnected(
        in_features=in_features, out_features=1, num_layers=6, layer_size=256
    )
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval().to(device)
    print(f"[init] Model loaded  (in_features={in_features}, rooms={n_rooms})")

    mesh = trimesh.load(STL, force="mesh")
    print(f"[init] Mesh: {len(mesh.vertices)} verts, {len(mesh.faces)} faces")

    _M.update(
        net         = net,
        device      = device,
        mesh        = mesh,
        b_min       = np.array(ckpt["bounds_min"], dtype=np.float32),
        b_max       = np.array(ckpt["bounds_max"], dtype=np.float32),
        in_features = in_features,
        freq_min    = freq_min,
        freq_max    = freq_max,
        log_fmin    = math.log(freq_min),
        log_fspan   = math.log(freq_max) - math.log(freq_min),
        z_meas      = z_meas,
        n_rooms     = n_rooms,
    )
    print(f"[init] Ready — z_meas={z_meas} m, "
          f"freq [{freq_min:.0f}–{freq_max:.0f} Hz], "
          f"air vol: EXTERIOR of mesh.\n")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/api/info")
def api_info():
    return jsonify(
        bounds_min  = _M["b_min"].tolist(),
        bounds_max  = _M["b_max"].tolist(),
        freq_min    = _M["freq_min"],
        freq_max    = _M["freq_max"],
        in_features = _M["in_features"],
        z_meas      = _M["z_meas"],      # measurement plane used in training
        n_rooms     = _M["n_rooms"],     # how many rooms trained on
    )


@app.route("/api/slice", methods=["POST"])
def api_slice():
    """
    POST body (JSON):
      src_x, src_y, src_z  — source position (m)
      frequency             — Hz  (clamped to trained range)
      source_db             — source power offset re training reference (dB)
      axis                  — 'x' | 'y' | 'z'
      pos                   — slice position along that axis (m)
                              defaults to z_meas (1.2 m) for z-axis slices
      resolution            — grid points per side (20–120)
    """
    d = request.get_json(force=True)

    sx        = float(d.get("src_x",      0.0))
    sy        = float(d.get("src_y",      0.0))
    sz        = float(d.get("src_z",      0.0))
    freq      = float(d.get("frequency",  1000.0))
    source_db = float(d.get("source_db",  0.0))
    axis      = d.get("axis", "z")
    source_db = float(d.get("source_db",  0.0))
    res       = min(120, max(20, int(d.get("resolution", 70))))

    # Default slice position: z_meas for z-axis (matches training data plane)
    default_pos = _M["z_meas"] if axis == "z" else 0.0
    pos = float(d.get("pos", default_pos))

    b_min  = _M["b_min"]
    b_max  = _M["b_max"]
    net    = _M["net"]
    device = _M["device"]
    mesh   = _M["mesh"]

    # Clamp frequency to trained range
    freq = float(np.clip(freq, _M["freq_min"], _M["freq_max"]))
    f_norm_val = (math.log(freq) - _M["log_fmin"]) / _M["log_fspan"]

    # ── 2-D sampling grid on the chosen slice plane ───────────────────────────
    if axis == "z":
        u = np.linspace(b_min[0], b_max[0], res, dtype=np.float32)
        v = np.linspace(b_min[1], b_max[1], res, dtype=np.float32)
        U, V = np.meshgrid(u, v)
        rx = U.ravel(); ry = V.ravel()
        rz = np.full(res * res, pos, dtype=np.float32)
        xlabel, ylabel = "X (m)", "Y (m)"
        src_u, src_v   = sx, sy
        src_on_axis    = sz

    elif axis == "y":
        u = np.linspace(b_min[0], b_max[0], res, dtype=np.float32)
        v = np.linspace(b_min[2], b_max[2], res, dtype=np.float32)
        U, V = np.meshgrid(u, v)
        rx = U.ravel(); rz = V.ravel()
        ry = np.full(res * res, pos, dtype=np.float32)
        xlabel, ylabel = "X (m)", "Z (m)"
        src_u, src_v   = sx, sz
        src_on_axis    = sy

    else:  # x
        u = np.linspace(b_min[1], b_max[1], res, dtype=np.float32)
        v = np.linspace(b_min[2], b_max[2], res, dtype=np.float32)
        U, V = np.meshgrid(u, v)
        ry = U.ravel(); rz = V.ravel()
        rx = np.full(res * res, pos, dtype=np.float32)
        xlabel, ylabel = "Y (m)", "Z (m)"
        src_u, src_v   = sy, sz
        src_on_axis    = sx

    pts = np.column_stack([rx, ry, rz])

    # ── Exterior = air volume; interior = solid geometry ──────────────────────
    inside   = mesh.contains(pts)
    exterior = ~inside

    # ── Combined SDF for exterior points (matches training ansatz) ────────────
    sdf_vals = np.zeros(len(pts), dtype=np.float32)
    if exterior.any():
        ext_pts = pts[exterior]
        with _PROXIMITY_LOCK:
            _, dist_mesh, _ = trimesh.proximity.closest_point(mesh, ext_pts)
        dist_bbox        = _bbox_sdf(ext_pts, b_min, b_max)
        sdf_vals[exterior] = np.minimum(
            dist_mesh.astype(np.float32),
            dist_bbox.astype(np.float32),
        )

    # ── Network inference ─────────────────────────────────────────────────────
    f_col = np.full(res * res, f_norm_val, dtype=np.float32)

    if _M["in_features"] == 7:
        inp = np.column_stack([
            rx, ry, rz,
            np.full_like(rx, sx),
            np.full_like(ry, sy),
            np.full_like(rz, sz),
            f_col,
        ])
    else:
        # Legacy 6-input checkpoint fallback
        inp = np.column_stack([rx, ry, rz,
                               np.full_like(rx, sx),
                               np.full_like(ry, sy),
                               np.full_like(rz, sz)])

    with torch.no_grad():
        nn_out = net(torch.tensor(inp, device=device)).cpu().numpy().ravel()

    # ── Ansatz: w = NN · tanh(combined_SDF) ──────────────────────────────────
    w = np.zeros_like(nn_out)
    w[exterior] = nn_out[exterior] * np.tanh(sdf_vals[exterior])

    # ── Convert to SPL ────────────────────────────────────────────────────────
    spl  = 10.0 * np.log10(np.maximum(w, 1e-12)) + 120.0
    spl += source_db

    # Legacy 6-input air absorption fallback
    if _M["in_features"] == 6:
        alpha_db_m = 0.004 * (freq / 1000.0) ** 2
        r_src = np.sqrt((rx - sx)**2 + (ry - sy)**2 + (rz - sz)**2)
        spl -= alpha_db_m * r_src

    # ── Mask solid interior as NaN (transparent in heatmap) ───────────────────
    spl[inside] = np.nan

    spl_2d = spl.reshape(res, res)
    valid  = spl_2d[~np.isnan(spl_2d)]

    spl_list = [
        [None if np.isnan(v) else round(float(v), 2) for v in row]
        for row in spl_2d
    ]

    return jsonify(
        spl         = spl_list,
        u           = u.tolist(),
        v           = v.tolist(),
        xlabel      = xlabel,
        ylabel      = ylabel,
        src_u       = float(src_u),
        src_v       = float(src_v),
        src_on_axis = float(src_on_axis),
        slice_pos   = float(pos),
        axis        = axis,
        spl_min     = float(valid.min()) if len(valid) else 0.0,
        spl_max     = float(valid.max()) if len(valid) else 100.0,
        freq_used   = float(freq),
        f_norm      = float(f_norm_val),
        z_meas      = float(_M["z_meas"]),
    )


if __name__ == "__main__":
    init()
    port = int(os.environ.get("PORT", 5002))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=False)