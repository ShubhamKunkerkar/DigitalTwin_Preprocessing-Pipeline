"""
Acoustic Digital Twin — Flask Backend
Serves the 2-D slice acoustic field computed by the trained SDF-PINN.
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import torch
import trimesh
from flask import Flask, jsonify, request, send_from_directory

app = Flask(__name__, static_folder=".")

# ── Global model state ────────────────────────────────────────────────────────
_M = {}   # holds net, device, mesh, bounds


def init():
    """Load model + STL once at startup."""
    from physicsnemo.models.mlp.fully_connected import FullyConnected

    CKPT = "acoustic_net_3d.pth"
    STL  = "Twin_006.stl"

    if not os.path.isfile(CKPT):
        raise FileNotFoundError(f"Checkpoint not found: {CKPT}  — run train.py first.")
    if not os.path.isfile(STL):
        raise FileNotFoundError(f"STL file not found: {STL}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[init] Device: {device}")

    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    net  = FullyConnected(in_features=6, out_features=1, num_layers=6, layer_size=256)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval().to(device)
    print("[init] Model loaded.")

    mesh = trimesh.load(STL, force="mesh")
    print(f"[init] Mesh loaded — {len(mesh.vertices)} verts, {len(mesh.faces)} faces")

    _M.update(
        net    = net,
        device = device,
        mesh   = mesh,
        b_min  = np.array(ckpt["bounds_min"], dtype=np.float32),
        b_max  = np.array(ckpt["bounds_max"], dtype=np.float32),
    )
    print("[init] Ready.\n")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/api/info")
def api_info():
    """Return room bounding box so the frontend can set slider limits."""
    return jsonify(
        bounds_min = _M["b_min"].tolist(),
        bounds_max = _M["b_max"].tolist(),
    )


@app.route("/api/slice", methods=["POST"])
def api_slice():
    """
    Compute a 2-D acoustic field slice and return SPL values.

    Body JSON:
      src_x, src_y, src_z  — virtual source position (m)
      frequency             — Hz  (100–8000)
      db_ref                — reference SPL offset (dB)
      axis                  — 'x' | 'y' | 'z'  (slice normal axis)
      pos                   — slice position along that axis (m)
      resolution            — grid points per side (30–120)
    """
    d    = request.get_json(force=True)
    sx   = float(d.get("src_x",   0))
    sy   = float(d.get("src_y",   0))
    sz   = float(d.get("src_z",   0))
    freq = float(d.get("frequency", 1000))
    db_ref = float(d.get("db_ref", 120))
    axis = d.get("axis", "z")
    pos  = float(d.get("pos",    0))
    res  = min(120, max(20, int(d.get("resolution", 70))))

    b_min  = _M["b_min"]
    b_max  = _M["b_max"]
    net    = _M["net"]
    device = _M["device"]
    mesh   = _M["mesh"]

    # ── Build 2-D sampling grid on the slice plane ────────────────────────────
    if axis == "z":
        u = np.linspace(b_min[0], b_max[0], res, dtype=np.float32)
        v = np.linspace(b_min[1], b_max[1], res, dtype=np.float32)
        U, V = np.meshgrid(u, v)
        rx = U.ravel(); ry = V.ravel()
        rz = np.full(res * res, pos, dtype=np.float32)
        xlabel, ylabel = "X (m)", "Y (m)"
        # source projected onto this slice
        src_u, src_v = sx, sy
        src_on_axis  = sz          # source's coord on the sliced axis

    elif axis == "y":
        u = np.linspace(b_min[0], b_max[0], res, dtype=np.float32)
        v = np.linspace(b_min[2], b_max[2], res, dtype=np.float32)
        U, V = np.meshgrid(u, v)
        rx = U.ravel(); rz = V.ravel()
        ry = np.full(res * res, pos, dtype=np.float32)
        xlabel, ylabel = "X (m)", "Z (m)"
        src_u, src_v = sx, sz
        src_on_axis  = sy

    else:  # x
        u = np.linspace(b_min[1], b_max[1], res, dtype=np.float32)
        v = np.linspace(b_min[2], b_max[2], res, dtype=np.float32)
        U, V = np.meshgrid(u, v)
        ry = U.ravel(); rz = V.ravel()
        rx = np.full(res * res, pos, dtype=np.float32)
        xlabel, ylabel = "Y (m)", "Z (m)"
        src_u, src_v = sy, sz
        src_on_axis  = sx

    pts = np.column_stack([rx, ry, rz])

    # ── Inside-room mask ──────────────────────────────────────────────────────
    inside = mesh.contains(pts)

    # ── SDF (distance to nearest wall) for interior points only ───────────────
    sdf_vals = np.zeros(len(pts), dtype=np.float32)
    if inside.any():
        _, dists, _ = trimesh.proximity.closest_point(mesh, pts[inside])
        sdf_vals[inside] = dists.astype(np.float32)

    # ── Neural network inference ───────────────────────────────────────────────
    inp = np.column_stack([
        rx, ry, rz,
        np.full_like(rx, sx),
        np.full_like(ry, sy),
        np.full_like(rz, sz),
    ])
    with torch.no_grad():
        nn_out = net(torch.tensor(inp, device=device)).cpu().numpy().ravel()

    # ── Exact Ansatz: w = NN * tanh(SDF)  →  w=0 at every wall ───────────────
    w = np.zeros_like(nn_out)
    w[inside] = nn_out[inside] * np.tanh(sdf_vals[inside])

    # ── Frequency-dependent air absorption (ISO 9613-1 approximation) ─────────
    # alpha ~ 0.004 * (f/1000)^2  dB/m  (20°C, 50% RH)
    alpha_db_m = 0.004 * (freq / 1000.0) ** 2
    r_src = np.sqrt((rx - sx)**2 + (ry - sy)**2 + (rz - sz)**2)
    air_loss = alpha_db_m * r_src           # dB

    # ── Convert energy → SPL ──────────────────────────────────────────────────
    spl = 10.0 * np.log10(np.maximum(w, 1e-12)) + db_ref - air_loss

    # Exterior → NaN  (Plotly heatmap renders these as transparent / masked)
    spl[~inside] = np.nan

    spl_2d = spl.reshape(res, res)

    # JSON-safe: replace NaN → None
    spl_list = [
        [None if np.isnan(v) else round(float(v), 2) for v in row]
        for row in spl_2d
    ]

    valid = spl_2d[~np.isnan(spl_2d)]
    return jsonify(
        spl        = spl_list,
        u          = u.tolist(),
        v          = v.tolist(),
        xlabel     = xlabel,
        ylabel     = ylabel,
        src_u      = float(src_u),
        src_v      = float(src_v),
        src_on_axis= float(src_on_axis),
        slice_pos  = float(pos),
        axis       = axis,
        spl_min    = float(valid.min()) if len(valid) else 0.0,
        spl_max    = float(valid.max()) if len(valid) else 100.0,
    )


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    init()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)