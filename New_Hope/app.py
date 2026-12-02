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

import glob
import os
import math
import numpy as np
import pandas as pd
import torch
import trimesh
from flask import Flask, jsonify, request, send_from_directory

from data_loader import Z_MEAS, FREQ_MIN, FREQ_MAX

# Measured 1/3-octave tracks (sibling folder to New_Hope by default)
_DEFAULT_DATA_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "Preprocessed_Datasets")
)

app = Flask(__name__, static_folder=".")

_M = {}   # global model state
_PROXIMITY_LOCK = threading.Lock()  # rtree is NOT thread-safe


# ── Helper: distance to nearest bbox face (always ≥ 0 for points inside box) ──
def _bbox_sdf(pts, bmin, bmax):
    d_lo = pts - bmin
    d_hi = bmax - pts
    return np.minimum(d_lo, d_hi).min(axis=1)


def _wall_slice_polylines(mesh, axis, pos, b_min, b_max):
    """STL cross-section at the slice plane, as UV polylines for the frontend."""
    center = (b_min + b_max) * 0.5
    if axis == "z":
        origin = [center[0], center[1], pos]
        normal = [0, 0, 1]
        uv_axes = (0, 1)
    elif axis == "y":
        origin = [center[0], pos, center[2]]
        normal = [0, 1, 0]
        uv_axes = (0, 2)
    else:
        origin = [pos, center[1], center[2]]
        normal = [1, 0, 0]
        uv_axes = (1, 2)

    section = mesh.section(plane_origin=origin, plane_normal=normal)
    if section is None:
        return []

    polylines = []
    for seg in section.discrete:
        if len(seg) < 2:
            continue
        polylines.append({
            "u": seg[:, uv_axes[0]].astype(float).tolist(),
            "v": seg[:, uv_axes[1]].astype(float).tolist(),
        })
    return polylines


def _spl_from_w(w):
    """Absolute SPL (dB re 20 µPa) — inverse of data_loader w_meas = 10^(SPL/10) / 1e6."""
    return 10.0 * np.log10(np.maximum(w, 1e-12) * 1e6)


def _load_measurement_meta(data_dir=None):
    """1/3-octave band centres and SPL range from *_track.csv (same as training data)."""
    data_dir = data_dir or _DEFAULT_DATA_DIR
    csv_files = sorted(glob.glob(os.path.join(data_dir, "*_track.csv")))
    if not csv_files:
        raise FileNotFoundError(
            f"No *_track.csv in {data_dir!r}. Expected Preprocessed_Datasets next to New_Hope."
        )

    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    in_range = (df["band"] >= FREQ_MIN) & (df["band"] <= FREQ_MAX)
    df = df.loc[in_range]

    bands = sorted(df["band"].astype(int).unique().tolist())
    spl = df["spl"].to_numpy(np.float64)
    return dict(
        bands=bands,
        spl_min=float(np.floor(spl.min())),
        spl_max=float(np.ceil(spl.max())),
        default_spl=float(np.median(spl)),
        default_band=1000 if 1000 in bands else bands[len(bands) // 2],
        data_dir=data_dir,
        n_rooms=len(csv_files),
    )


def _nearest_band(hz, bands):
    arr = np.asarray(bands, dtype=np.float64)
    return float(arr[np.argmin(np.abs(arr - hz))])


def _eval_spl_at_point(net, device, mesh, b_min, b_max, x, y, z, sx, sy, sz, f_norm_val, in_features):
    """SPL (dB) at one receiver point — used to pin absolute source level."""
    pt = np.array([x, y, z], dtype=np.float32)
    if mesh.contains(pt.reshape(1, 3))[0]:
        with _PROXIMITY_LOCK:
            closest, _, _ = trimesh.proximity.closest_point(mesh, pt.reshape(1, 3))
        outward = pt - closest[0]
        n = float(np.linalg.norm(outward))
        pt = closest[0] + (outward / n if n > 1e-6 else np.array([0.0, 0.0, 0.05], dtype=np.float32))

    pt = pt.reshape(1, 3).astype(np.float32)
    x, y, z = float(pt[0, 0]), float(pt[0, 1]), float(pt[0, 2])

    with _PROXIMITY_LOCK:
        _, dist_mesh, _ = trimesh.proximity.closest_point(mesh, pt)
    dist_bbox = _bbox_sdf(pt, b_min, b_max)[0]
    sdf = float(np.minimum(dist_mesh, dist_bbox))

    if in_features == 7:
        inp = np.array([[x, y, z, sx, sy, sz, f_norm_val]], dtype=np.float32)
    else:
        inp = np.array([[x, y, z, sx, sy, sz]], dtype=np.float32)

    with torch.no_grad():
        nn_out = net(torch.tensor(inp, device=device)).item()

    w = nn_out * np.tanh(sdf)
    return float(_spl_from_w(w))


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

    meas = _load_measurement_meta()
    print(f"[init] Measurements: {meas['n_rooms']} rooms, "
          f"{len(meas['bands'])} bands, SPL {meas['spl_min']:.0f}–{meas['spl_max']:.0f} dB")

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
        bands       = meas["bands"],
        spl_min     = meas["spl_min"],
        spl_max     = meas["spl_max"],
        default_spl = meas["default_spl"],
        default_band= meas["default_band"],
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
        bounds_min   = _M["b_min"].tolist(),
        bounds_max   = _M["b_max"].tolist(),
        bands        = _M["bands"],          # 1/3-octave centres (Hz) from CSV
        spl_min      = _M["spl_min"],        # measured SPL range (dB re 20 µPa)
        spl_max      = _M["spl_max"],
        default_spl  = _M["default_spl"],
        default_band = _M["default_band"],
        freq_min     = _M["freq_min"],
        freq_max     = _M["freq_max"],
        in_features  = _M["in_features"],
        z_meas       = _M["z_meas"],
        n_rooms      = _M["n_rooms"],
    )


@app.route("/api/slice", methods=["POST"])
def api_slice():
    """
    POST body (JSON):
      src_x, src_y, src_z  — source position (m)
      frequency             — Hz  (snapped to nearest 1/3-octave band from CSV)
      source_spl            — absolute SPL at source (dB re 20 µPa); field scaled to match
      axis                  — 'x' | 'y' | 'z'
      pos                   — slice position along that axis (m)
                              defaults to z_meas (1.2 m) for z-axis slices
      resolution            — grid points per side (20–120)
    """
    d = request.get_json(force=True)

    sx        = float(d.get("src_x",      0.0))
    sy        = float(d.get("src_y",      0.0))
    sz        = float(d.get("src_z",      0.0))
    freq       = float(d.get("frequency", _M["default_band"]))
    source_spl = float(d.get("source_spl", _M["default_spl"]))
    axis       = d.get("axis", "z")
    res        = min(120, max(20, int(d.get("resolution", 70))))

    # Default slice position: z_meas for z-axis (matches training data plane)
    default_pos = _M["z_meas"] if axis == "z" else 0.0
    pos = float(d.get("pos", default_pos))

    b_min  = _M["b_min"]
    b_max  = _M["b_max"]
    net    = _M["net"]
    device = _M["device"]
    mesh   = _M["mesh"]
    bands  = _M["bands"]

    # Snap to measured 1/3-octave band (same values as band column in CSV)
    freq = _nearest_band(freq, bands)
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

    # ── Absolute SPL (dB re 20 µPa), same units as CSV spl column ─────────────
    spl = _spl_from_w(w)

    # Pin absolute level at source: shift field so SPL(source) == source_spl
    spl_at_src = _eval_spl_at_point(
        net, device, mesh, b_min, b_max,
        sx, sy, sz, sx, sy, sz, f_norm_val, _M["in_features"],
    )
    if spl_at_src is not None and np.isfinite(spl_at_src):
        spl += source_spl - spl_at_src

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

    walls = _wall_slice_polylines(mesh, axis, pos, b_min, b_max)

    return jsonify(
        spl         = spl_list,
        u           = u.tolist(),
        v           = v.tolist(),
        walls       = walls,
        xlabel      = xlabel,
        ylabel      = ylabel,
        src_u       = float(src_u),
        src_v       = float(src_v),
        src_on_axis = float(src_on_axis),
        slice_pos   = float(pos),
        axis        = axis,
        spl_min     = float(valid.min()) if len(valid) else _M["spl_min"],
        spl_max     = float(valid.max()) if len(valid) else _M["spl_max"],
        freq_used   = float(freq),
        source_spl  = float(source_spl),
        spl_at_src  = float(spl_at_src) if spl_at_src is not None else None,
        f_norm      = float(f_norm_val),
        z_meas      = float(_M["z_meas"]),
    )


if __name__ == "__main__":
    init()
    port = int(os.environ.get("PORT", 5005))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=False)