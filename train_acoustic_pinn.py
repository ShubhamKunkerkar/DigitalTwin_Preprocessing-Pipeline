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
# Gradient Helper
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
    # Physics Constants
    # ========================================================

    D_val = 10.0
    c_val = 343.0
    m_val = 0.01
    alpha_val = 0.15

    # ========================================================
    # Load Data
    # ========================================================

    log.info("Loading transient acoustic data...")

    # target_band removed so we load ALL frequencies
    sensor_data = load_transient_data()

    # ========================================================
    # REQUIRED DATA FORMAT (Now 6D)
    # ========================================================
    #
    # Your loader MUST now return:
    #
    # src_x
    # src_y
    # recv_x
    # recv_y
    # t
    # freq
    # w
    #
    # ========================================================

    src_x_data = torch.tensor(
        sensor_data["src_x"],
        device=device,
        dtype=torch.float32
    )

    src_y_data = torch.tensor(
        sensor_data["src_y"],
        device=device,
        dtype=torch.float32
    )

    recv_x_data = torch.tensor(
        sensor_data["recv_x"],
        device=device,
        dtype=torch.float32
    )

    recv_y_data = torch.tensor(
        sensor_data["recv_y"],
        device=device,
        dtype=torch.float32
    )

    t_data = torch.tensor(
        sensor_data["t"],
        device=device,
        dtype=torch.float32
    )
    
    f_data = torch.tensor(
        sensor_data["freq"],
        device=device,
        dtype=torch.float32
    )

    w_data = torch.tensor(
        sensor_data["w"],
        device=device,
        dtype=torch.float32
    )

    norm_stats = sensor_data["norm_stats"]

    # ========================================================
    # NORMALIZATION STATS
    # ========================================================

    src_x_mean = norm_stats["src_x_mean"]
    src_x_std = norm_stats["src_x_std"]

    src_y_mean = norm_stats["src_y_mean"]
    src_y_std = norm_stats["src_y_std"]

    recv_x_mean = norm_stats["recv_x_mean"]
    recv_x_std = norm_stats["recv_x_std"]

    recv_y_mean = norm_stats["recv_y_mean"]
    recv_y_std = norm_stats["recv_y_std"]

    t_mean = norm_stats["t_mean"]
    t_std = norm_stats["t_std"]
    
    f_mean = norm_stats["f_mean"]
    f_std = norm_stats["f_std"]

    w_mean = norm_stats["w_mean"]
    w_std = norm_stats["w_std"]

    # ========================================================
    # Spatial Bounds
    # ========================================================

    x_min = recv_x_data.min().item()
    x_max = recv_x_data.max().item()

    y_min = recv_y_data.min().item()
    y_max = recv_y_data.max().item()

    t_min = t_data.min().item()
    t_max = t_data.max().item()
    
    f_min = f_data.min().item()
    f_max = f_data.max().item()

    # ========================================================
    # STL Boundary
    # ========================================================

    log.info("Loading STL boundaries...")

    bnd_pts, bnd_normals = load_boundary_from_stl(
        z_height=2.6
    )

    bx_norm = (
        bnd_pts[:, 0:1] - recv_x_mean
    ) / (recv_x_std + 1e-8)

    by_norm = (
        bnd_pts[:, 1:2] - recv_y_mean
    ) / (recv_y_std + 1e-8)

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
    # NETWORK (Now 6 Inputs)
    # ========================================================

    acoustic_net = FullyConnected(
        in_features=6,
        out_features=1,
        num_layers=6,
        layer_size=256
    ).to(device)

    # ========================================================
    # OPTIMIZER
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
    # TRAINING CONFIG
    # ========================================================

    EPOCHS = 5000

    N_COLLOC = 4096

    N_BND_SAMPLES = min(1000, N_bnd)

    DATA_WEIGHT = 1.0
    PDE_WEIGHT = 10.0
    BND_WEIGHT = 5.0

    log.info("Starting training...")

    # ========================================================
    # TRAIN LOOP
    # ========================================================

    for epoch in range(EPOCHS):

        optimizer.zero_grad()

        # ====================================================
        # SUPERVISED DATA LOSS
        # ====================================================

        pred_w = acoustic_net(

            torch.cat([

                src_x_data,
                src_y_data,
                recv_x_data,
                recv_y_data,
                t_data,
                f_data

            ], dim=-1)

        )

        data_loss = torch.nn.functional.mse_loss(
            pred_w,
            w_data
        )

        # ====================================================
        # INTERIOR COLLOCATION
        # ====================================================

        src_xc = (
            torch.rand((N_COLLOC, 1), device=device)
            * (x_max - x_min)
            + x_min
        )

        src_yc = (
            torch.rand((N_COLLOC, 1), device=device)
            * (y_max - y_min)
            + y_min
        )

        recv_xc = (
            torch.rand((N_COLLOC, 1), device=device)
            * (x_max - x_min)
            + x_min
        ).requires_grad_(True)

        recv_yc = (
            torch.rand((N_COLLOC, 1), device=device)
            * (y_max - y_min)
            + y_min
        ).requires_grad_(True)

        tc = (
            torch.rand((N_COLLOC, 1), device=device)
            * (t_max - t_min)
            + t_min
        ).requires_grad_(True)
        
        fc = (
            torch.rand((N_COLLOC, 1), device=device)
            * (f_max - f_min)
            + f_min
        )

        w_norm = acoustic_net(

            torch.cat([

                src_xc,
                src_yc,
                recv_xc,
                recv_yc,
                tc,
                fc

            ], dim=-1)

        )

        # ====================================================
        # Un-normalize
        # ====================================================

        w_real = w_norm * w_std + w_mean

        # ====================================================
        # Derivatives (Physics happens at Receiver)
        # ====================================================

        w_dt = grad(w_real, tc) / t_std

        w_dx = grad(w_real, recv_xc) / recv_x_std
        w_dy = grad(w_real, recv_yc) / recv_y_std

        w_dxx = grad(w_dx, recv_xc) / recv_x_std
        w_dyy = grad(w_dy, recv_yc) / recv_y_std

        # ====================================================
        # PDE Residual
        # ====================================================

        pde_residual = (

            w_dt
            - D_val * (w_dxx + w_dyy)
            + c_val * m_val * w_real

        )

        pde_loss = torch.mean(
            pde_residual ** 2
        ) / (w_std ** 2)

        # ====================================================
        # BOUNDARY LOSS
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

        tb = (
            torch.rand((N_BND_SAMPLES, 1), device=device)
            * (t_max - t_min)
            + t_min
        ).requires_grad_(True)
        
        fb = (
            torch.rand((N_BND_SAMPLES, 1), device=device)
            * (f_max - f_min)
            + f_min
        )

        # Random source positions

        src_xb = (
            torch.rand((N_BND_SAMPLES, 1), device=device)
            * (x_max - x_min)
            + x_min
        )

        src_yb = (
            torch.rand((N_BND_SAMPLES, 1), device=device)
            * (y_max - y_min)
            + y_min
        )

        w_b_norm = acoustic_net(

            torch.cat([

                src_xb,
                src_yb,
                xb,
                yb,
                tb,
                fb

            ], dim=-1)

        )

        w_b_real = w_b_norm * w_std + w_mean

        w_bx = grad(w_b_real, xb) / recv_x_std
        w_by = grad(w_b_real, yb) / recv_y_std

        # ====================================================
        # Robin Boundary Condition
        # ====================================================

        bnd_residual = (

            D_val * (
                w_bx * nb_x
                + w_by * nb_y
            )

            + (c_val * alpha_val / 4.0) * w_b_real

        )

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
        # BACKPROP
        # ====================================================

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            acoustic_net.parameters(),
            1.0
        )

        optimizer.step()

        # ====================================================
        # LR SCHEDULER
        # ====================================================

        if epoch % 100 == 0:

            scheduler.step()

            log.info(

                f"Epoch {epoch:>5d} | "
                f"Total: {total_loss.item():.4e} | "
                f"Data: {data_loss.item():.4e} | "
                f"PDE: {pde_loss.item():.4e} | "
                f"BND: {bnd_loss.item():.4e}"

            )

    # ========================================================
    # SAVE MODEL
    # ========================================================

    torch.save(

        {
            "model_state_dict": acoustic_net.state_dict(),
            "norm_stats": norm_stats
        },

        "acoustic_net_6d.pth"

    )

    log.info("Saved -> acoustic_net_6d.pth")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    run_training()