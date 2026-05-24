"""
data_loader.py  —  Load real acoustic measurements for Physics NEMO training.

CSV schema (all *_track.csv files in Preprocessed_Datasets/):
  segment       int    time segment index (1–N)
  num_readings  int    number of averaged readings → used as confidence weight
  X, Y          float  sensor position in room coordinate frame (m)
  t_seconds     float  elapsed time (s)
  band          int    1/3-octave centre frequency (Hz)
  spl           float  measured Sound Pressure Level (dB re 20 µPa)

What this module returns
────────────────────────
  recv_{x,y,z}  (N,)  receiver coordinates — Z fixed at Z_MEAS (ear height)
  src_xyz       (N,3) ambient-source proxy = STL bbox centre, repeated N times
  f_norm        (N,)  log-normalised frequency in [0,1], matching train.py
  freq_hz       (N,)  raw frequency (Hz), for diagnostics
  w_meas        (N,)  acoustic energy proxy  = 10^(SPL/10) / 1e6
  weight        (N,)  per-row confidence (num_readings / mean), mean ≈ 1
  spl           (N,)  raw SPL (dB), for diagnostics / dB-space loss option
  sdf           (N,)  combined SDF at each receiver (precomputed if STL given)
  n_rooms       int   number of CSV files loaded
"""

import glob
import os

import numpy as np
import pandas as pd
import trimesh

# ── Constants ─────────────────────────────────────────────────────────────────
Z_MEAS   = 1.2    # typical ear/desk height for classroom measurements (m)
FREQ_MIN = 63.0   # Hz  — must match train.py
FREQ_MAX = 8000.0 # Hz  — must match train.py

_LOG_FMIN  = float(np.log(FREQ_MIN))
_LOG_FSPAN = float(np.log(FREQ_MAX) - np.log(FREQ_MIN))


# ── SDF helpers (duplicated from train.py to avoid circular import) ───────────

def _bbox_sdf(pts: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> np.ndarray:
    """Distance from each point to the nearest bounding-box face (≥ 0 inside)."""
    d_lo = pts - bmin
    d_hi = bmax - pts
    return np.minimum(d_lo, d_hi).min(axis=1)


def _combined_sdf(pts: np.ndarray, mesh: trimesh.Trimesh,
                   bmin: np.ndarray, bmax: np.ndarray,
                   chunk: int = 500) -> np.ndarray:
    """
    min(dist_to_mesh_surface, dist_to_bbox_wall).
    Points inside the mesh get SDF = 0 (boundary — tanh → 0).
    Computed in chunks to avoid OOM on large arrays.
    """
    sdf = np.zeros(len(pts), dtype=np.float32)
    inside = mesh.contains(pts)
    ext_mask = ~inside

    if ext_mask.any():
        ext_pts = pts[ext_mask]
        dist_mesh = np.empty(len(ext_pts), dtype=np.float32)
        for i in range(0, len(ext_pts), chunk):
            blk = ext_pts[i : i + chunk]
            _, d, _ = trimesh.proximity.closest_point(mesh, blk)
            dist_mesh[i : i + chunk] = d.astype(np.float32)

        dist_bbox = _bbox_sdf(ext_pts, bmin, bmax).astype(np.float32)
        sdf[ext_mask] = np.minimum(dist_mesh, dist_bbox)

    return sdf


# ── Main loader ───────────────────────────────────────────────────────────────

def load_training_data(
    preprocessed_dir: str = "Preprocessed_Datasets",
    stl_path:         str = "Twin_006.stl",
    z_meas:         float = Z_MEAS,
    freq_min:       float = FREQ_MIN,
    freq_max:       float = FREQ_MAX,
    precompute_sdf:  bool = True,
) -> dict:
    """
    Load all *_track.csv files and prepare arrays for train.py.

    Parameters
    ----------
    preprocessed_dir : folder containing *_track.csv files
    stl_path         : path to STL mesh (used for SDF precompute + source proxy)
    z_meas           : fixed measurement height in metres (default 1.2 m)
    freq_min/max     : frequency bounds — must match train.py constants
    precompute_sdf   : if True and STL exists, precompute SDF at data points
                       (one-time cost, saves time inside training loop)

    Returns
    -------
    dict with numpy arrays (all float32) and metadata.
    """
    # ── 1. Discover and load CSVs ─────────────────────────────────────────────
    csv_files = sorted(glob.glob(os.path.join(preprocessed_dir, "*_track.csv")))
    if not csv_files:
        raise FileNotFoundError(
            f"No *_track.csv files found in {preprocessed_dir!r}.\n"
            f"Expected files like  Preprocessed_Datasets/B315_track.csv"
        )

    print(f"[data_loader] Loading {len(csv_files)} room CSV(s) from {preprocessed_dir!r}")
    dfs = []
    for f in csv_files:
        tmp = pd.read_csv(f)
        room = os.path.basename(f).replace("_track.csv", "")
        tmp["room"] = room
        print(f"  {room:20s}  {len(tmp):4d} rows  "
              f"X={tmp['X'].iloc[0]:.3f}  Y={tmp['Y'].iloc[0]:.3f}")
        dfs.append(tmp)

    df = pd.concat(dfs, ignore_index=True)

    # ── 2. Filter to trained frequency range ──────────────────────────────────
    in_range = (df["band"] >= freq_min) & (df["band"] <= freq_max)
    n_dropped = (~in_range).sum()
    df = df[in_range].reset_index(drop=True)
    print(f"[data_loader] {len(df)} rows kept  "
          f"({n_dropped} dropped outside {freq_min:.0f}–{freq_max:.0f} Hz)")

    N = len(df)

    # ── 3. Receiver coordinates (X, Y from CSV; Z fixed at ear height) ────────
    recv_x = df["X"].to_numpy(np.float32)
    recv_y = df["Y"].to_numpy(np.float32)
    recv_z = np.full(N, z_meas, dtype=np.float32)

    # ── 4. Frequency → log-normalised [0,1] matching train.py ────────────────
    freq_hz = df["band"].to_numpy(np.float32)
    f_norm  = ((np.log(freq_hz) - _LOG_FMIN) / _LOG_FSPAN).astype(np.float32)
    f_norm  = np.clip(f_norm, 0.0, 1.0)

    # ── 5. SPL → acoustic energy proxy ───────────────────────────────────────
    spl    = df["spl"].to_numpy(np.float32)
    w_meas = (10.0 ** (spl / 10.0) / 1e6).astype(np.float32)

    # ── 6. Confidence weights from num_readings ───────────────────────────────
    #   Normalised so the mean weight ≈ 1 (keeps data-loss scale stable).
    num_readings = df["num_readings"].to_numpy(np.float32)
    weight = (num_readings / num_readings.mean()).astype(np.float32)

    # ── 7. Ambient source proxy = STL bounding-box centre ────────────────────
    #   Ambient noise has no single point source.  We use the room's geometric
    #   centre as a stable proxy — the network learns to match measured energy
    #   given this fixed "diffuse source" reference.
    src_x = src_y = src_z = 0.0
    mesh   = None
    b_min  = b_max = None

    if os.path.isfile(stl_path):
        print(f"[data_loader] Loading STL for source proxy + SDF: {stl_path}")
        mesh  = trimesh.load(stl_path, force="mesh")
        b_min = mesh.bounds[0].astype(np.float32)
        b_max = mesh.bounds[1].astype(np.float32)
        centre = (b_min + b_max) / 2.0
        src_x, src_y, src_z = float(centre[0]), float(centre[1]), float(centre[2])
        print(f"  Bbox   : {b_min} → {b_max}")
        print(f"  Source proxy (bbox centre): ({src_x:.3f}, {src_y:.3f}, {src_z:.3f})")
    else:
        print(f"[data_loader] STL not found — source proxy = (0, 0, 0)")

    src_xyz = np.tile(
        np.array([[src_x, src_y, src_z]], dtype=np.float32),
        (N, 1)
    )  # shape (N, 3)

    # ── 8. Precompute combined SDF at all data points (optional) ─────────────
    #   Avoids recomputing inside the training loop.
    sdf = None
    if precompute_sdf and mesh is not None:
        print(f"[data_loader] Precomputing SDF at {N} data points …")
        pts3d = np.column_stack([recv_x, recv_y, recv_z])
        sdf   = _combined_sdf(pts3d, mesh, b_min, b_max)
        print(f"  SDF range: [{sdf.min():.4f}, {sdf.max():.4f}] m")
    elif precompute_sdf:
        print("[data_loader] Skipping SDF precompute (no STL).  "
              "train.py will compute it at runtime.")

    # ── 9. Summary ─────────────────────────────────────────────────────────────
    print(f"\n[data_loader] Dataset summary")
    print(f"  Rooms       : {len(csv_files)}")
    print(f"  Total rows  : {N}")
    print(f"  SPL range   : {spl.min():.1f} – {spl.max():.1f} dB")
    print(f"  w range     : {w_meas.min():.2e} – {w_meas.max():.2e}")
    print(f"  Z_meas      : {z_meas} m")
    print(f"  Freq range  : {freq_hz.min():.0f} – {freq_hz.max():.0f} Hz\n")

    return dict(
        # Receiver positions
        recv_x   = recv_x,          # (N,)  float32
        recv_y   = recv_y,          # (N,)  float32
        recv_z   = recv_z,          # (N,)  float32  — fixed at z_meas
        # Source proxy
        src_xyz  = src_xyz,         # (N,3) float32
        # Frequency
        f_norm   = f_norm,          # (N,)  float32  log-normalised [0,1]
        freq_hz  = freq_hz,         # (N,)  float32  raw Hz, for diagnostics
        # Targets
        w_meas   = w_meas,          # (N,)  float32  acoustic energy proxy
        spl      = spl,             # (N,)  float32  raw dB, for diagnostics
        weight   = weight,          # (N,)  float32  confidence (≈ 1 mean)
        # SDF (may be None if STL absent or precompute_sdf=False)
        sdf      = sdf,             # (N,)  float32 | None
        # Metadata
        n_rooms  = len(csv_files),
        z_meas   = z_meas,
        b_min    = b_min,           # (3,) | None
        b_max    = b_max,           # (3,) | None
    )


# ── Boundary loader (unchanged from original) ─────────────────────────────────

def load_boundary_from_stl(stl_path="Twin_006.stl", z_height=2.6, num_samples=2000):
    """Sample wall-boundary points at a given Z-slice from the STL mesh."""
    mesh = trimesh.load(stl_path)
    segments, face_indices = trimesh.intersections.mesh_plane(
        mesh,
        plane_normal=[0, 0, 1],
        plane_origin=[0, 0, z_height],
        return_faces=True,
    )

    if segments is None or len(segments) == 0:
        raise ValueError(f"No mesh intersection found at z={z_height}")

    p1   = segments[:, 0, :2]
    vecs = segments[:, 1, :2] - p1
    lengths = np.linalg.norm(vecs, axis=1)

    normals_2d = mesh.face_normals[face_indices][:, :2]
    xy_mag = np.linalg.norm(normals_2d, axis=1)

    mask = (lengths > 1e-6) & (xy_mag > 1e-3)
    p1, vecs, lengths, normals_2d = (
        p1[mask], vecs[mask], lengths[mask], normals_2d[mask]
    )
    normals_2d = normals_2d / np.linalg.norm(normals_2d, axis=1, keepdims=True)

    probs   = lengths / lengths.sum()
    idx     = np.random.choice(len(p1), size=num_samples, p=probs)
    t_rand  = np.random.rand(num_samples, 1)

    points  = (p1[idx] + t_rand * vecs[idx]).astype(np.float32)
    normals = normals_2d[idx].astype(np.float32)

    valid = np.isfinite(points).all(axis=1) & np.isfinite(normals).all(axis=1)
    return points[valid], normals[valid]