import torch
import logging
import numpy as np

from physicsnemo.models.mlp.fully_connected import FullyConnected
from physicsnemo.distributed import DistributedManager

from data_loader import (
    load_transient_data,
    load_boundary_from_stl
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s"
)

log = logging.getLogger("acoustic_pinn")


# ============================================================
# Gradient helper
# ============================================================

def grad(output, input_tensor):

    return torch.autograd.grad(
        output,
        input_tensor,
        grad_outputs=torch.ones_like(output),
        create_graph=True,
        retain_graph=True
    )[0]


# ============================================================
# Main Training
# ============================================================

def run_training():

    DistributedManager.initialize()

    device = DistributedManager().device

    # ========================================================
    # Physics constants (Real-world units)
    # ========================================================

    D_val = 10.0
    c_val = 343.0
    m_val = 0.01
    alpha_val = 0.15

    # ========================================================
    # Load sensor data
    # ========================================================

    log.info("Loading sensor data...")

    sensor_data = load_transient_data(
        target_band=1000
    )

    x_data = torch.tensor(
        sensor_data["x"],
        device=device,
        dtype=torch.float32
    )

    y_data = torch.tensor(
        sensor_data["y"],
        device=device,
        dtype=torch.float32
    )

    t_data = torch.tensor(
        sensor_data["t"],
        device=device,
        dtype=torch.float32
    )

    w_data = torch.tensor(
        sensor_data["w"],
        device=device,
        dtype=torch.float32
    )

    norm_stats = sensor_data["norm_stats"]
    
    # Extract stats for scaling physics formulas
    x_mean, x_std = norm_stats["x_mean"], norm_stats["x_std"]
    y_mean, y_std = norm_stats["y_mean"], norm_stats["y_std"]
    t_mean, t_std = norm_stats["t_mean"], norm_stats["t_std"]
    w_mean, w_std = norm_stats["w_mean"], norm_stats["w_std"]

    N_data = x_data.shape[0]

    # ========================================================
    # Spatial bounds for true collocation sampling (Normalized)
    # ========================================================

    x_min = x_data.min().item()
    x_max = x_data.max().item()

    y_min = y_data.min().item()
    y_max = y_data.max().item()

    t_min = t_data.min().item()
    t_max = t_data.max().item()

    # ========================================================
    # Load STL boundaries
    # ========================================================

    log.info("Loading boundary geometry...")

    bnd_pts, bnd_normals = load_boundary_from_stl(
        z_height=2.6
    )

    # CRITICAL FIX 1: Normalize boundary points using sensor data stats
    bx_norm = (bnd_pts[:, 0:1] - x_mean) / (x_std + 1e-8)
    by_norm = (bnd_pts[:, 1:2] - y_mean) / (y_std + 1e-8)

    bx_data = torch.tensor(
        bx_norm,
        device=device,
        dtype=torch.float32
    )

    by_data = torch.tensor(
        by_norm,
        device=device,
        dtype=torch.float32
    )

    nx_data = torch.tensor(
        bnd_normals[:, 0:1],
        device=device,
        dtype=torch.float32
    )

    ny_data = torch.tensor(
        bnd_normals[:, 1:2],
        device=device,
        dtype=torch.float32
    )

    N_bnd = bx_data.shape[0]

    # ========================================================
    # NETWORK
    # ========================================================
    #
    # IMPORTANT FIX:
    # REMOVE q OUTPUT
    #
    # The previous network could "cheat"
    # by learning q = PDE residual.
    #
    # Now:
    # network ONLY predicts acoustic field w.
    #
    # ========================================================

    acoustic_net = FullyConnected(
        in_features=3,
        out_features=1,
        num_layers=6,
        layer_size=256
    ).to(device)

    # ========================================================
    # Optimizer
    # ========================================================

    optimizer = torch.optim.Adam(
        acoustic_net.parameters(),
        lr=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer,
        gamma=0.995
    )

    # ========================================================
    # Training config
    # ========================================================

    EPOCHS = 5000

    N_COLLOC = 4096

    N_BND_SAMPLES = min(1000, N_bnd)

    # ========================================================
    # Loss weights
    # ========================================================

    DATA_WEIGHT = 1.0
    PDE_WEIGHT = 10.0
    BND_WEIGHT = 5.0

    log.info("Starting Training...")

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for epoch in range(EPOCHS):

        optimizer.zero_grad()

        # ====================================================
        # A. SUPERVISED SENSOR LOSS
        # ====================================================

        pred_w = acoustic_net(
            torch.cat(
                [x_data, y_data, t_data],
                dim=-1
            )
        )

        data_loss = torch.nn.functional.mse_loss(
            pred_w,
            w_data
        )

        # ====================================================
        # B. TRUE INTERIOR COLLOCATION
        # ====================================================
        #
        # IMPORTANT FIX:
        # Randomly sample WHOLE domain,
        # not only sensor positions.
        #
        # ====================================================

        xc = (
            torch.rand(
                (N_COLLOC, 1),
                device=device
            ) * (x_max - x_min)
            + x_min
        ).requires_grad_(True)

        yc = (
            torch.rand(
                (N_COLLOC, 1),
                device=device
            ) * (y_max - y_min)
            + y_min
        ).requires_grad_(True)

        tc = (
            torch.rand(
                (N_COLLOC, 1),
                device=device
            ) * (t_max - t_min)
            + t_min
        ).requires_grad_(True)

        w_c_norm = acoustic_net(
            torch.cat([xc, yc, tc], dim=-1)
        )

        # CRITICAL FIX 2: Un-normalize W to real-world energy
        w_real = w_c_norm * w_std + w_mean

        # ====================================================
        # Derivatives (Chain Rule Applied)
        # ====================================================

        w_dt = grad(w_real, tc) / t_std

        w_dx = grad(w_real, xc) / x_std
        w_dy = grad(w_real, yc) / y_std

        w_dxx = grad(w_dx, xc) / x_std
        w_dyy = grad(w_dy, yc) / y_std

        # ====================================================
        # PDE residual (Real-World Space)
        # ====================================================

        pde_residual = (
            w_dt
            - D_val * (w_dxx + w_dyy)
            + c_val * m_val * w_real
        )

        # Scale PDE loss down so it doesn't overwhelm the normalized MSE loss
        pde_loss = torch.mean(
            pde_residual ** 2
        ) / (w_std ** 2)

        # ====================================================
        # C. BOUNDARY LOSS
        # ====================================================

        b_idx = torch.randint(
            0,
            N_bnd,
            (N_BND_SAMPLES,),
            device=device
        )

        xb = bx_data[b_idx].detach().requires_grad_(True)

        yb = by_data[b_idx].detach().requires_grad_(True)

        nb_x = nx_data[b_idx]
        nb_y = ny_data[b_idx]

        # Random temporal sampling

        tb = (
            torch.rand(
                (N_BND_SAMPLES, 1),
                device=device
            ) * (t_max - t_min)
            + t_min
        ).requires_grad_(True)

        w_b_norm = acoustic_net(
            torch.cat([xb, yb, tb], dim=-1)
        )
        
        # CRITICAL FIX 3: Un-normalize Boundary W
        w_b_real = w_b_norm * w_std + w_mean

        # ====================================================
        # Boundary derivatives (Chain Rule Applied)
        # ====================================================

        w_bx = grad(w_b_real, xb) / x_std
        w_by = grad(w_b_real, yb) / y_std

        # ====================================================
        # Robin BC (Real-World Space)
        # ====================================================

        bnd_residual = (
            D_val * (
                w_bx * nb_x
                + w_by * nb_y
            )
            + (c_val * alpha_val / 4.0) * w_b_real
        )

        # Scale BND loss down to match magnitude
        bnd_loss = torch.mean(
            bnd_residual ** 2
        ) / (w_std ** 2)

        # ====================================================
        # TOTAL LOSS
        # ====================================================

        total_loss = (
            DATA_WEIGHT * data_loss
            + PDE_WEIGHT * pde_loss
            + BND_WEIGHT * bnd_loss
        )

        # ====================================================
        # Backprop
        # ====================================================

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            acoustic_net.parameters(),
            1.0
        )

        optimizer.step()

        # ====================================================
        # LR scheduler
        # ====================================================

        if epoch % 100 == 0:

            scheduler.step()

            log.info(
                f"Epoch {epoch:>5d} | "
                f"Total: {total_loss.item():.4e} | "
                f"Data: {data_loss.item():.4e} | "
                f"PDE: {pde_loss.item():.4e} | "
                f"Bnd: {bnd_loss.item():.4e}"
            )

    # ========================================================
    # Save model
    # ========================================================

    torch.save(
        {
            "model_state_dict": acoustic_net.state_dict(),
            "norm_stats": norm_stats
        },
        "acoustic_net_2d.pth"
    )

    log.info("Saved -> acoustic_net_2d.pth")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    run_training()