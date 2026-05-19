import torch
import numpy as np
import logging
from physicsnemo.models.mlp.fully_connected import FullyConnected
from physicsnemo.distributed import DistributedManager

from acoustic_pde import AcousticDiffusionEquation
from data_loader import load_transient_data

# Use standard Python logging so output is guaranteed to appear
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
log = logging.getLogger("acoustic_pinn")


def run_training():
    # ── Init ─────────────────────────────────────────────────────────────────
    DistributedManager.initialize()
    dist   = DistributedManager()
    device = dist.device
    log.info(f"Device: {device}")

    # ── 1. PDE constants ──────────────────────────────────────────────────────
    D_val, c_val, m_val = 10.0, 343.0, 0.01
    log.info("PDE constants set.")

    # ── 2. Network ────────────────────────────────────────────────────────────
    acoustic_net = FullyConnected(
        in_features=4,
        out_features=3,
        num_layers=4,
        layer_size=256,
    ).to(device)
    log.info(f"Network ready: {sum(p.numel() for p in acoustic_net.parameters()):,} params")

    # ── 3. Data ───────────────────────────────────────────────────────────────
    log.info("Loading data...")
    invar_data, outvar_data = load_transient_data(target_band=1000)

    x_data = torch.tensor(invar_data["x"], dtype=torch.float32, device=device)
    y_data = torch.tensor(invar_data["y"], dtype=torch.float32, device=device)
    z_data = torch.tensor(invar_data["z"], dtype=torch.float32, device=device)
    t_data = torch.tensor(invar_data["t"], dtype=torch.float32, device=device)
    w_data = torch.tensor(outvar_data["w"], dtype=torch.float32, device=device)

    N = x_data.shape[0]
    log.info(f"Loaded {N} measurement points.")

    if N == 0:
        log.error("No data loaded! Check paths: 'Preprocessed_Datasets/' and "
                  "'Datasets/locations_transforms.csv' exist and contain *_track.csv files.")
        return

    log.info(f"  x range : [{x_data.min():.2f}, {x_data.max():.2f}]")
    log.info(f"  y range : [{y_data.min():.2f}, {y_data.max():.2f}]")
    log.info(f"  t range : [{t_data.min():.2f}, {t_data.max():.2f}] s")
    log.info(f"  w range : [{w_data.min():.4e}, {w_data.max():.4e}]")

    # ── 4. Optimizer & scheduler ──────────────────────────────────────────────
    optimizer = torch.optim.Adam(acoustic_net.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.5)

    # ── 5. Helper: autograd gradient ─────────────────────────────────────────
    def grad(output, input_tensor):
        return torch.autograd.grad(
            output,
            input_tensor,
            grad_outputs=torch.ones_like(output),
            create_graph=True,
            retain_graph=True,
        )[0]

    # ── 6. Training loop ──────────────────────────────────────────────────────
    N_COLLOC = min(4096, N)   # guard: can't sample more than N
    EPOCHS   = 2000
    log.info(f"Starting training: {EPOCHS} epochs, {N_COLLOC} collocation pts/epoch")

    for epoch in range(EPOCHS):
        optimizer.zero_grad()

        # (a) Data loss
        x_in    = torch.cat([x_data, y_data, z_data, t_data], dim=-1)
        out     = acoustic_net(x_in)
        w_pred  = out[:, 0:1]
        data_loss = torch.nn.functional.mse_loss(w_pred, w_data)

        # (b) PDE collocation loss
        idx = torch.randint(0, N, (N_COLLOC,), device=device)
        xc  = x_data[idx].detach().requires_grad_(True)
        yc  = y_data[idx].detach().requires_grad_(True)
        zc  = z_data[idx].detach().requires_grad_(True)
        tc  = t_data[idx].detach().requires_grad_(True)

        out_c = acoustic_net(torch.cat([xc, yc, zc, tc], dim=-1))
        w_c   = out_c[:, 0:1]
        q_c   = out_c[:, 1:2]

        w_dt  = grad(w_c, tc)
        w_dxx = grad(grad(w_c, xc), xc)
        w_dyy = grad(grad(w_c, yc), yc)
        w_dzz = grad(grad(w_c, zc), zc)

        pde_residual = w_dt - D_val*(w_dxx+w_dyy+w_dzz) + c_val*m_val*w_c - q_c
        pde_loss = (pde_residual ** 2).mean()

        # (c) Backprop
        total_loss = data_loss + pde_loss
        total_loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 100 == 0:
            log.info(
                f"Epoch {epoch:>4d} | "
                f"total={total_loss.item():.4e} | "
                f"data={data_loss.item():.4e} | "
                f"pde={pde_loss.item():.4e}"
            )

    # ── 7. Save ───────────────────────────────────────────────────────────────
    torch.save(acoustic_net.state_dict(), "acoustic_net.pth")
    log.info("Training complete. Model saved → acoustic_net.pth")


if __name__ == "__main__":
    run_training()