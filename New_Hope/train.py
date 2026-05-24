"""
train.py  —  Physics NEMO  |  3-D SDF-PINN with real acoustic data supervision

Loss = PDE residual loss  +  λ_data · weighted data loss
         (physics)                   (real sensor CSVs)

PDE:   -D·∇²w + α(f)·w = source        (diffusion-absorption, Helmholtz-like)
Data:  w_pred(recv, src_proxy, f) ≈ w_meas  for each measured (X,Y,freq) point

Boundary condition (enforced via tanh-SDF ansatz):
  w = 0  on mesh surface  AND  on bounding-box walls

Inputs to the network (7):
  X, Y, Z   — receiver position (m)
  SrcX, SrcY, SrcZ — source position (m)
  f_norm    — log-normalised frequency in [0, 1]
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import os
import numpy as np
import torch
import trimesh
from physicsnemo.models.mlp.fully_connected import FullyConnected

from data_loader import (
    load_training_data,
    Z_MEAS, FREQ_MIN, FREQ_MAX,
    _bbox_sdf, _combined_sdf,
)

# ── Physics constants ─────────────────────────────────────────────────────────
C   = 343.0   # speed of sound (m/s)
D   = 10.0    # diffuse-field diffusion coefficient
M   = 0.01    # base room absorption coefficient (broadband)

# ── Source (PDE interior points only) ─────────────────────────────────────────
SOURCE_AMP = 100.0   # energy units (training scale)
SIGMA      = 0.5     # Gaussian spread (m)

# ── Frequency range (log-uniform, must match data_loader) ─────────────────────
_LOG_FMIN  = float(np.log(FREQ_MIN))
_LOG_FMAX  = float(np.log(FREQ_MAX))
_LOG_FSPAN = _LOG_FMAX - _LOG_FMIN

# ── Data supervision hyperparameters ──────────────────────────────────────────
LAMBDA_DATA   = 0.5    # weight of data loss relative to PDE loss
WARMUP_EPOCHS = 500    # ramp λ_data from 0 → LAMBDA_DATA over this many epochs
                       # lets the network learn coarse physics before data pulls it
DATA_BATCH    = 256    # rows sampled from CSVs per training step


def bbox_sdf(pts, bmin, bmax):
    """Signed distance to nearest bbox face (always ≥ 0 for interior points)."""
    d_lo = pts - bmin
    d_hi = bmax - pts
    return np.minimum(d_lo, d_hi).min(axis=1)


def generate_sdf_pool(stl_path="Twin_006.stl", target_pool=50_000):
    """
    Sample exterior air-volume points (inside bbox, outside mesh) and
    compute combined SDF = min(dist_to_mesh, dist_to_bbox_wall).
    """
    if not os.path.exists(stl_path):
        raise FileNotFoundError(f"STL not found: {stl_path}")

    print("Loading 3-D mesh …")
    mesh = trimesh.load(stl_path, force="mesh")
    bmin, bmax = mesh.bounds
    print(f"  Bounding box: {bmin} → {bmax}")

    print("Sampling EXTERIOR points (inside bbox, outside mesh) in batches …")
    valid = []
    batch = 8_000
    while len(valid) < target_pool:
        cands    = np.random.uniform(bmin, bmax, (batch, 3))
        interior = mesh.contains(cands)
        valid.extend(cands[~interior])
        print(f"  {min(len(valid), target_pool):>6d} / {target_pool} exterior pts")

    exterior_pts = np.array(valid)[:target_pool]

    print("Computing SDF (mesh surface + bbox walls) …")
    dist_mesh = []
    chunk = 1_000
    for i in range(0, len(exterior_pts), chunk):
        blk = exterior_pts[i : i + chunk]
        _, d, _ = trimesh.proximity.closest_point(mesh, blk)
        dist_mesh.extend(d)
        print(f"  {min(i + chunk, target_pool):>6d} / {target_pool} SDF values done")

    dist_mesh = np.array(dist_mesh, dtype=np.float32)
    dist_bbox = bbox_sdf(exterior_pts, bmin, bmax).astype(np.float32)
    sdf = np.minimum(dist_mesh, dist_bbox)

    return exterior_pts, sdf, bmin, bmax


def prepare_data_tensors(data: dict, mesh: trimesh.Trimesh,
                         b_min: np.ndarray, b_max: np.ndarray,
                         device: str) -> dict:
    """
    Convert data_loader output to GPU tensors for training.
    Computes SDF at data points if not already precomputed.
    """
    recv_x  = data["recv_x"]
    recv_y  = data["recv_y"]
    recv_z  = data["recv_z"]
    src_xyz = data["src_xyz"]
    f_norm  = data["f_norm"]
    w_meas  = data["w_meas"]
    weight  = data["weight"]

    # SDF at data points (precomputed in data_loader, or compute now)
    sdf = data.get("sdf")
    if sdf is None:
        print("[train] Precomputing SDF at data points (not done in data_loader) …")
        pts3d = np.column_stack([recv_x, recv_y, recv_z])
        sdf   = _combined_sdf(pts3d, mesh, b_min, b_max)

    # Build 7-column input matching train network: [X Y Z SrcX SrcY SrcZ f_norm]
    inp = np.column_stack([
        recv_x, recv_y, recv_z,
        src_xyz[:, 0], src_xyz[:, 1], src_xyz[:, 2],
        f_norm,
    ]).astype(np.float32)

    return dict(
        inp    = torch.tensor(inp,    device=device),             # (N, 7)
        sdf    = torch.tensor(sdf,    device=device).unsqueeze(1),# (N, 1)
        w_meas = torch.tensor(w_meas, device=device).unsqueeze(1),# (N, 1)
        weight = torch.tensor(weight, device=device).unsqueeze(1),# (N, 1)
        N      = len(recv_x),
    )


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'─'*60}")
    print(f"  Physics NEMO  —  SDF-PINN + Real Data Supervision")
    print(f"  Device      : {device}")
    print(f"  Inputs      : X Y Z  SrcX SrcY SrcZ  f_norm  [7 total]")
    print(f"  Freq range  : {FREQ_MIN:.0f} – {FREQ_MAX:.0f} Hz  (log-uniform)")
    print(f"  λ_data      : {LAMBDA_DATA}  (warmup: {WARMUP_EPOCHS} epochs)")
    print(f"{'─'*60}\n")

    # ── 1. Load real measurement data ─────────────────────────────────────────
    print("=" * 60)
    print("  Loading real acoustic measurement CSVs …")
    print("=" * 60)
    data = load_training_data(
        preprocessed_dir="Preprocessed_Datasets",
        stl_path="Twin_006.stl",
        z_meas=Z_MEAS,
        freq_min=FREQ_MIN,
        freq_max=FREQ_MAX,
        precompute_sdf=True,    # one-time cost, saves time in training loop
    )
    n_rooms = data["n_rooms"]
    print(f"Loaded {data['N'] if 'N' in data else len(data['recv_x'])} "
          f"data points from {n_rooms} rooms.\n")

    # ── 2. Generate exterior physics (PDE) pool from STL ──────────────────────
    print("=" * 60)
    print("  Generating PDE collocation points from STL …")
    print("=" * 60)
    pts, sdf_pts, b_min, b_max = generate_sdf_pool()
    mesh = trimesh.load("Twin_006.stl", force="mesh")

    pts_t   = torch.tensor(pts,     dtype=torch.float32, device=device)
    sdf_t   = torch.tensor(sdf_pts, dtype=torch.float32, device=device).unsqueeze(1)

    # ── 3. Move data tensors to device ────────────────────────────────────────
    print("\nMoving data tensors to device …")
    dt = prepare_data_tensors(data, mesh, b_min, b_max, device)
    N_data = dt["N"]
    print(f"  Data tensor shape: {dt['inp'].shape}  (N={N_data})\n")

    # ── 4. Network: 7 inputs (X Y Z SrcX SrcY SrcZ f_norm) → 1 output ────────
    net = FullyConnected(
        in_features=7, out_features=1, num_layers=6, layer_size=256
    ).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)

    BATCH    = 4_096
    N_EPOCHS = 5_000

    print("Training …\n")
    print(f"  {'Epoch':>6}  {'PDE loss':>12}  {'Data loss':>12}  "
          f"{'λ_data':>8}  {'Total':>12}")
    print(f"  {'─'*6}  {'─'*12}  {'─'*12}  {'─'*8}  {'─'*12}")

    for epoch in range(N_EPOCHS):
        optimizer.zero_grad()

        # ── λ_data warmup: ramp from 0 → LAMBDA_DATA over WARMUP_EPOCHS ──────
        lam = LAMBDA_DATA * min(1.0, epoch / max(WARMUP_EPOCHS, 1))

        # ════════════════════════════════════════════════════════════════════
        # PDE LOSS — collocation points sampled from exterior air volume
        # ════════════════════════════════════════════════════════════════════
        idx   = torch.randperm(len(pts_t), device=device)[:BATCH]
        coord = pts_t[idx].requires_grad_(True)
        sdf_b = sdf_t[idx]

        rxc = coord[:, 0:1]
        ryc = coord[:, 1:2]
        rzc = coord[:, 2:3]

        # Source sampled from exterior pool (parametric source position)
        src_idx = torch.randint(0, len(pts_t), (BATCH,), device=device)
        sxc = pts_t[src_idx, 0:1]
        syc = pts_t[src_idx, 1:2]
        szc = pts_t[src_idx, 2:3]

        # Log-uniform frequency
        freq_hz = torch.exp(
            torch.rand(BATCH, 1, device=device) * _LOG_FSPAN + _LOG_FMIN
        )
        f_norm_pde = (torch.log(freq_hz) - _LOG_FMIN) / _LOG_FSPAN

        # Frequency-dependent air absorption
        freq_khz    = freq_hz / 1000.0
        m_air       = 0.00046 * freq_khz ** 2
        alpha_total = C * M + 4.0 * m_air * C

        # Ansatz: w = NN(7) · tanh(SDF) — enforces w=0 on both boundaries
        nn_pde = net(torch.cat([rxc, ryc, rzc, sxc, syc, szc, f_norm_pde], dim=-1))
        w_pde  = nn_pde * torch.tanh(sdf_b)

        # Spatial gradients via autograd
        ones = torch.ones_like(w_pde)
        w_x  = torch.autograd.grad(w_pde, rxc, grad_outputs=ones,           create_graph=True)[0]
        w_y  = torch.autograd.grad(w_pde, ryc, grad_outputs=ones,           create_graph=True)[0]
        w_z  = torch.autograd.grad(w_pde, rzc, grad_outputs=ones,           create_graph=True)[0]
        w_xx = torch.autograd.grad(w_x,   rxc, grad_outputs=torch.ones_like(w_x), create_graph=True)[0]
        w_yy = torch.autograd.grad(w_y,   ryc, grad_outputs=torch.ones_like(w_y), create_graph=True)[0]
        w_zz = torch.autograd.grad(w_z,   rzc, grad_outputs=torch.ones_like(w_z), create_graph=True)[0]

        # Gaussian source term
        r2_src = (rxc - sxc)**2 + (ryc - syc)**2 + (rzc - szc)**2
        source = SOURCE_AMP * torch.exp(-r2_src / (2 * SIGMA**2))

        # PDE residual: -D·∇²w + α(f)·w = source
        pde_res  = -D * (w_xx + w_yy + w_zz) + alpha_total * w_pde - source
        pde_loss = torch.mean(pde_res ** 2)

        # ════════════════════════════════════════════════════════════════════
        # DATA LOSS — real SPL measurements from CSV files
        # ════════════════════════════════════════════════════════════════════
        #
        # At each measured (X, Y, Z_meas, f), the network prediction should
        # match the measured acoustic energy w_meas = 10^(SPL/10) / 1e6.
        #
        # Source proxy = STL bbox centre (stable ambient reference).
        # Rows are weighted by num_readings (higher = more confident average).
        # ─────────────────────────────────────────────────────────────────────
        di      = torch.randperm(N_data, device=device)[:DATA_BATCH]
        d_inp   = dt["inp"][di]          # (DATA_BATCH, 7)
        d_sdf   = dt["sdf"][di]          # (DATA_BATCH, 1)
        d_w     = dt["w_meas"][di]       # (DATA_BATCH, 1)  target energy
        d_wt    = dt["weight"][di]       # (DATA_BATCH, 1)  confidence weight

        # Predictions using the same tanh-SDF ansatz
        nn_data  = net(d_inp)
        w_data   = nn_data * torch.tanh(d_sdf)

        # Weighted MSE in energy space.
        # Alternative: dB-space loss → torch.mean(d_wt * (10*log10(w_data/d_w))**2)
        data_loss = torch.mean(d_wt * (w_data - d_w) ** 2)

        # ════════════════════════════════════════════════════════════════════
        # COMBINED LOSS
        # ════════════════════════════════════════════════════════════════════
        total_loss = pde_loss + lam * data_loss
        total_loss.backward()
        optimizer.step()

        if epoch % 100 == 0:
            print(f"  {epoch:6d}  {pde_loss.item():12.4e}  "
                  f"{data_loss.item():12.4e}  {lam:8.3f}  "
                  f"{total_loss.item():12.4e}")

    # ── Save checkpoint ───────────────────────────────────────────────────────
    torch.save({
        "model_state_dict" : net.state_dict(),
        "bounds_min"       : b_min.tolist(),
        "bounds_max"       : b_max.tolist(),
        "freq_min"         : FREQ_MIN,
        "freq_max"         : FREQ_MAX,
        "in_features"      : 7,
        "z_meas"           : Z_MEAS,
        "n_rooms"          : n_rooms,
        "lambda_data"      : LAMBDA_DATA,
    }, "acoustic_net_3d.pth")

    print("\n✓ Training complete — saved acoustic_net_3d.pth")
    print(f"  Rooms used for data supervision : {n_rooms}")
    print(f"  Air volume : exterior of mesh, clipped to bounding box")
    print(f"  Boundaries : mesh surface + bbox walls (tanh-SDF ansatz)")
    print(f"  Parametric : source position  +  frequency [{FREQ_MIN:.0f}–{FREQ_MAX:.0f} Hz]")
    print(f"  λ_data     : {LAMBDA_DATA}  (warmed up over {WARMUP_EPOCHS} epochs)")


if __name__ == "__main__":
    main()