import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import os
import torch
from physicsnemo.models.mlp.fully_connected import FullyConnected
import trimesh
import numpy as np

# ── Physics constants ─────────────────────────────────────────────────────────
C   = 343.0   # speed of sound (m/s)
D   = 10.0    # diffuse-field diffusion coefficient
M   = 0.01    # base room absorption coefficient (broadband)

# ── Source ────────────────────────────────────────────────────────────────────
SOURCE_AMP = 100.0   # arbitrary energy units (training scale)
SIGMA      = 0.5     # Gaussian spread (m)

# ── Frequency range trained over (log-uniform) ────────────────────────────────
FREQ_MIN =   63.0    # Hz
FREQ_MAX = 8000.0    # Hz

# ── Derived log constants ─────────────────────────────────────────────────────
_LOG_FMIN  = float(np.log(FREQ_MIN))
_LOG_FMAX  = float(np.log(FREQ_MAX))
_LOG_FSPAN = _LOG_FMAX - _LOG_FMIN


def bbox_sdf(pts, bmin, bmax):
    """
    Signed distance from each point to the nearest face of the axis-aligned
    bounding box.  Points INSIDE the box get a positive value (distance to
    nearest wall); points outside get a negative value.  We only ever call
    this on points we know are inside the box, so the result is always ≥ 0.
    """
    # distance to each of the 6 faces
    d_lo = pts - bmin          # (N, 3)  positive inside
    d_hi = bmax - pts          # (N, 3)  positive inside
    # minimum over all 6 faces → how far from the nearest bbox wall
    return np.minimum(d_lo, d_hi).min(axis=1)   # (N,)


def generate_sdf_pool(stl_path="Twin_006.stl", target_pool=50_000):
    """
    Sample points OUTSIDE the mesh but INSIDE the bounding box (exterior air
    volume) and compute a combined SDF = min(dist_to_mesh, dist_to_bbox_wall).
    This makes tanh(SDF) → 0 on BOTH the mesh surface and the bbox boundary.
    """
    if not os.path.exists(stl_path):
        raise FileNotFoundError(f"STL not found: {stl_path}")

    print("Loading 3-D mesh…")
    mesh = trimesh.load(stl_path, force="mesh")
    bmin, bmax = mesh.bounds
    print(f"  Bounding box: {bmin} → {bmax}")

    # ── Exterior sampling (inside bbox, outside mesh) ─────────────────────────
    print("Sampling EXTERIOR points (inside bbox, outside mesh) in batches…")
    valid = []
    batch = 8_000          # larger batches are fine; most points will be exterior
    while len(valid) < target_pool:
        cands  = np.random.uniform(bmin, bmax, (batch, 3))
        inside = mesh.contains(cands)          # True = inside mesh → reject
        exterior = cands[~inside]              # keep only exterior points
        valid.extend(exterior)
        print(f"  {min(len(valid), target_pool):>6d} / {target_pool} exterior points collected")

    exterior_pts = np.array(valid)[:target_pool]

    # ── Combined SDF: min(dist_to_mesh_surface, dist_to_bbox_wall) ───────────
    #   Both boundaries act as Dirichlet walls for the PDE.
    print("Computing distance to mesh surface in chunks…")
    dist_mesh = []
    chunk = 1_000
    for i in range(0, len(exterior_pts), chunk):
        blk = exterior_pts[i : i + chunk]
        _, d, _ = trimesh.proximity.closest_point(mesh, blk)
        dist_mesh.extend(d)
        print(f"  {min(i + chunk, target_pool):>6d} / {target_pool} mesh-SDF values done")

    dist_mesh = np.array(dist_mesh)

    print("Computing distance to bounding-box walls…")
    dist_bbox = bbox_sdf(exterior_pts, bmin, bmax)   # always ≥ 0 for interior pts

    # Combined SDF — zero on whichever boundary is closer
    sdf = np.minimum(dist_mesh, dist_bbox)

    return exterior_pts, sdf, bmin, bmax


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'─'*55}")
    print(f"  3-D Parametric SDF-PINN  (EXTERIOR air volume)")
    print(f"  Device : {device}")
    print(f"  Inputs : X Y Z  SrcX SrcY SrcZ  f_norm  [7 total]")
    print(f"  Freq   : {FREQ_MIN:.0f} – {FREQ_MAX:.0f} Hz  (log-uniform)")
    print(f"  Air vol: inside bbox, OUTSIDE mesh")
    print(f"{'─'*55}\n")

    # ── Data pool ─────────────────────────────────────────────────────────────
    pts, sdf, b_min, b_max = generate_sdf_pool()

    pts_t = torch.tensor(pts, dtype=torch.float32, device=device)
    sdf_t = torch.tensor(sdf, dtype=torch.float32, device=device).unsqueeze(1)

    # ── Network: 7 inputs ─────────────────────────────────────────────────────
    net = FullyConnected(
        in_features=7, out_features=1, num_layers=6, layer_size=256
    ).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)

    BATCH    = 4_096
    N_EPOCHS = 5_000

    print("Training…\n")
    for epoch in range(N_EPOCHS):
        optimizer.zero_grad()

        # ── Batch of exterior receiver coords ─────────────────────────────────
        idx   = torch.randperm(len(pts_t), device=device)[:BATCH]
        coord = pts_t[idx].requires_grad_(True)
        sdf_b = sdf_t[idx]

        rxc = coord[:, 0:1]
        ryc = coord[:, 1:2]
        rzc = coord[:, 2:3]

        # ── Source also sampled from EXTERIOR pool ────────────────────────────
        src_idx = torch.randint(0, len(pts_t), (BATCH,), device=device)
        sxc = pts_t[src_idx, 0:1]
        syc = pts_t[src_idx, 1:2]
        szc = pts_t[src_idx, 2:3]

        # ── Log-uniform frequency ─────────────────────────────────────────────
        freq_hz = torch.exp(
            torch.rand(BATCH, 1, device=device) * _LOG_FSPAN + _LOG_FMIN
        )
        f_norm = (torch.log(freq_hz) - _LOG_FMIN) / _LOG_FSPAN   # [0, 1]

        # ── Frequency-dependent absorption ────────────────────────────────────
        freq_khz    = freq_hz / 1000.0
        m_air       = 0.00046 * freq_khz ** 2
        alpha_air   = 4.0 * m_air * C
        alpha_total = C * M + alpha_air

        # ── Ansatz: w = NN(7) · tanh(combined_SDF) ───────────────────────────
        #   → w = 0 on mesh surface  AND  on bbox walls automatically
        nn_out = net(torch.cat([rxc, ryc, rzc, sxc, syc, szc, f_norm], dim=-1))
        w_real = nn_out * torch.tanh(sdf_b)

        # ── Spatial gradients ─────────────────────────────────────────────────
        ones = torch.ones_like(w_real)
        w_x  = torch.autograd.grad(w_real, rxc, grad_outputs=ones, create_graph=True)[0]
        w_y  = torch.autograd.grad(w_real, ryc, grad_outputs=ones, create_graph=True)[0]
        w_z  = torch.autograd.grad(w_real, rzc, grad_outputs=ones, create_graph=True)[0]
        w_xx = torch.autograd.grad(w_x, rxc, grad_outputs=torch.ones_like(w_x), create_graph=True)[0]
        w_yy = torch.autograd.grad(w_y, ryc, grad_outputs=torch.ones_like(w_y), create_graph=True)[0]
        w_zz = torch.autograd.grad(w_z, rzc, grad_outputs=torch.ones_like(w_z), create_graph=True)[0]

        # ── 3-D Gaussian source term ──────────────────────────────────────────
        r2_src = (rxc - sxc)**2 + (ryc - syc)**2 + (rzc - szc)**2
        source = SOURCE_AMP * torch.exp(-r2_src / (2 * SIGMA**2))

        # ── PDE residual: -D·∇²w + α(f)·w = source ───────────────────────────
        pde_res = -D * (w_xx + w_yy + w_zz) + alpha_total * w_real - source

        loss = torch.mean(pde_res ** 2)
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0:
            print(f"  Epoch {epoch:5d} / {N_EPOCHS}  |  PDE loss: {loss.item():.4e}")

    # ── Save checkpoint ───────────────────────────────────────────────────────
    torch.save({
        "model_state_dict": net.state_dict(),
        "bounds_min":  b_min.tolist(),
        "bounds_max":  b_max.tolist(),
        "freq_min":    FREQ_MIN,
        "freq_max":    FREQ_MAX,
        "in_features": 7,
    }, "acoustic_net_3d.pth")

    print("\n✓ Training complete — saved to acoustic_net_3d.pth")
    print(f"  Air volume : exterior of mesh, clipped to bounding box")
    print(f"  Boundaries : mesh surface + bbox walls (both enforced via tanh-SDF ansatz)")
    print(f"  Parametric : source position  +  frequency [{FREQ_MIN:.0f}–{FREQ_MAX:.0f} Hz]")


if __name__ == "__main__":
    main()