import logging

import torch
from physicsnemo.models.mlp.fully_connected import FullyConnected
from physicsnemo.distributed import DistributedManager

from data_loader import load_training_data, load_boundary_from_stl

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
log = logging.getLogger("train")

# Physics
D     = 10.0    # Diffusion coefficient (m²/s)
C     = 343.0   # Speed of sound (m/s)
M     = 0.01    # Absorption coefficient
ALPHA = 0.15    # Wall absorption factor

# Training
EPOCHS     = 5000
N_COLLOC   = 4096
N_BND      = 1000
W_DATA     = 1.0
W_PDE      = 10.0
W_BND      = 5.0
CHECKPOINT = "acoustic_net.pth"


def grad(y, x):
    return torch.autograd.grad(
        y, x, grad_outputs=torch.ones_like(y), create_graph=True, retain_graph=True
    )[0]


def main():
    DistributedManager.initialize()
    device = DistributedManager().device

    log.info("Loading training data...")
    data = load_training_data()
    s = data["stats"]

    def tensor(key, req_grad=False):
        return torch.tensor(data[key], dtype=torch.float32, device=device).requires_grad_(req_grad)

    src_x  = tensor("src_x")
    src_y  = tensor("src_y")
    recv_x = tensor("recv_x")
    recv_y = tensor("recv_y")
    t_d    = tensor("t")
    f_d    = tensor("freq")
    w_d    = tensor("w")

    def bounds(key):
        v = torch.tensor(data[key], device=device)
        return v.min().item(), v.max().item()

    x_lo, x_hi = bounds("recv_x")
    y_lo, y_hi = bounds("recv_y")
    t_lo, t_hi = bounds("t")
    f_lo, f_hi = bounds("freq")

    log.info("Loading STL boundary...")
    bnd_pts, bnd_normals = load_boundary_from_stl()
    bx = torch.tensor((bnd_pts[:, 0:1] - s["x_mean"]) / (s["x_std"] + 1e-8), device=device)
    by = torch.tensor((bnd_pts[:, 1:2] - s["y_mean"]) / (s["y_std"] + 1e-8), device=device)
    nx = torch.tensor(bnd_normals[:, 0:1], device=device)
    ny = torch.tensor(bnd_normals[:, 1:2], device=device)
    N_bnd_pts = bx.shape[0]

    net = FullyConnected(in_features=6, out_features=1, num_layers=6, layer_size=256).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)

    def sample(n, lo, hi, req_grad=False):
        return (torch.rand(n, 1, device=device) * (hi - lo) + lo).requires_grad_(req_grad)

    def forward(*cols):
        return net(torch.cat(cols, dim=-1))

    log.info("Training...")
    for epoch in range(EPOCHS):
        optimizer.zero_grad()

        # ── Data loss ────────────────────────────────────────────
        loss_data = torch.nn.functional.mse_loss(
            forward(src_x, src_y, recv_x, recv_y, t_d, f_d), w_d
        )

        # ── PDE residual on collocation points ───────────────────
        rxc = sample(N_COLLOC, x_lo, x_hi, req_grad=True)
        ryc = sample(N_COLLOC, y_lo, y_hi, req_grad=True)
        tc  = sample(N_COLLOC, t_lo, t_hi, req_grad=True)
        sxc = sample(N_COLLOC, x_lo, x_hi)
        syc = sample(N_COLLOC, y_lo, y_hi)
        fc  = sample(N_COLLOC, f_lo, f_hi)

        w_real = forward(sxc, syc, rxc, ryc, tc, fc) * s["w_std"] + s["w_mean"]

        w_t  = grad(w_real, tc)  / s["t_std"]
        w_x  = grad(w_real, rxc) / s["x_std"]
        w_y  = grad(w_real, ryc) / s["y_std"]
        w_xx = grad(w_x,   rxc)  / s["x_std"]
        w_yy = grad(w_y,   ryc)  / s["y_std"]

        # Acoustic diffusion: ∂w/∂t = D∇²w − c·m·w
        pde_res  = w_t - D * (w_xx + w_yy) + C * M * w_real
        loss_pde = torch.mean(pde_res ** 2) / s["w_std"] ** 2

        # ── Robin boundary condition ──────────────────────────────
        bi  = torch.randint(0, N_bnd_pts, (N_BND,), device=device)
        xb  = bx[bi].detach().requires_grad_(True)
        yb  = by[bi].detach().requires_grad_(True)
        tb  = sample(N_BND, t_lo, t_hi, req_grad=True)
        fb  = sample(N_BND, f_lo, f_hi)
        sxb = sample(N_BND, x_lo, x_hi)
        syb = sample(N_BND, y_lo, y_hi)

        w_b = forward(sxb, syb, xb, yb, tb, fb) * s["w_std"] + s["w_mean"]
        # D(∇w · n) + (c·α/4)·w = 0
        bnd_res  = D * (grad(w_b, xb) / s["x_std"] * nx[bi] +
                        grad(w_b, yb) / s["y_std"] * ny[bi]) + (C * ALPHA / 4) * w_b
        loss_bnd = torch.mean(bnd_res ** 2) / s["w_std"] ** 2

        # ── Optimise ─────────────────────────────────────────────
        loss = W_DATA * loss_data + W_PDE * loss_pde + W_BND * loss_bnd
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()

        if epoch % 100 == 0:
            scheduler.step()
            log.info(
                f"Epoch {epoch:5d} | total={loss.item():.3e} | "
                f"data={loss_data.item():.3e} | pde={loss_pde.item():.3e} | "
                f"bnd={loss_bnd.item():.3e}"
            )

    torch.save({"model_state_dict": net.state_dict(), "stats": s}, CHECKPOINT)
    log.info(f"Saved → {CHECKPOINT}")


if __name__ == "__main__":
    main()
