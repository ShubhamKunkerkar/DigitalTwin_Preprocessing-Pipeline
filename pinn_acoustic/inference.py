#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Standalone inference script for the trained PINN Acoustic model.
================================================================

After training with pinn_acoustic_solver.py, use this script to predict
SPL heatmaps for arbitrary bell positions, source strengths, and frequencies
WITHOUT retraining.

Usage examples:
    # Original bell position, 1000 Hz
    python inference.py --bell_x 1211.57 --bell_y 630.20 --source_db 71.07 --freq 1000

    # Move bell to a different room
    python inference.py --bell_x 600.0 --bell_y 400.0 --source_db 80.0 --freq 5000

    # Generate heatmaps at ALL frequency bands
    python inference.py --bell_x 1211.57 --bell_y 630.20 --source_db 103.5 --freq all

    # Custom resolution
    python inference.py --bell_x 1211.57 --bell_y 630.20 --source_db 80.0 --freq 1000 --resolution 300
"""

from __future__ import annotations

import os
import sys
import argparse
import logging

import numpy as np
import pandas as pd
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable

import torch

from physicsnemo.sym.key import Key
from physicsnemo.sym.models.fourier_net import FourierNetArch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════
# CONSTANTS (must match training)
# ═══════════════════════════════════════════════════════════════

LOG_F_MIN = np.log10(100.0)
LOG_F_MAX = np.log10(16000.0)

FREQ_BANDS_HZ = np.array([
    100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
    1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000,
    6300, 8000, 10000, 12500, 16000,
])


# ═══════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════

def load_model(checkpoint_dir: str, device: str = "cuda"):
    """Load the trained FourierNetArch from a PhysicsNeMo checkpoint."""

    input_keys = [
        Key("x"), Key("y"),
        Key("x_s"), Key("y_s"),
        Key("S0"), Key("f"),
        Key("sdf"),
    ]
    output_keys = [Key("u"), Key("alpha")]

    from physicsnemo.sym.models.fourier_net import FourierNetArch
    from physicsnemo.sym.models.activation import Activation

    net = FourierNetArch(
        input_keys=input_keys,
        output_keys=output_keys,
        frequencies=("axis", [i for i in range(10)]),
        frequencies_params=("axis", [i for i in range(10)]),
        layer_size=256,
        nr_layers=6,
        skip_connections=True,
        activation_fn=Activation.SILU,
    )

    # Find checkpoint file
    ckpt_path = None
    for fname in sorted(os.listdir(checkpoint_dir)):
        if fname.endswith(".pth") and "acoustic_net" in fname:
            ckpt_path = os.path.join(checkpoint_dir, fname)
            break

    if ckpt_path is None:
        # Try looking for generic checkpoint
        for fname in sorted(os.listdir(checkpoint_dir)):
            if fname.endswith(".pth"):
                ckpt_path = os.path.join(checkpoint_dir, fname)
                break

    if ckpt_path is None:
        raise FileNotFoundError(
            f"No .pth checkpoint found in {checkpoint_dir}. "
            f"Available files: {os.listdir(checkpoint_dir)}"
        )

    logger.info(f"Loading checkpoint: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)

    # PhysicsNeMo saves with a potential prefix — try both
    try:
        net.load_state_dict(state_dict)
    except RuntimeError:
        # Try stripping module prefix
        new_sd = {}
        for k, v in state_dict.items():
            new_key = k.replace("module.", "").replace("_impl.", "")
            new_sd[new_key] = v
        net.load_state_dict(new_sd, strict=False)

    net.to(device)
    net.eval()
    logger.info("Model loaded successfully")
    return net


def load_norm_params(network_dir: str):
    """Load normalisation parameters saved during training."""
    norm_path = os.path.join(network_dir, "norm_params.npz")
    bell_path = os.path.join(network_dir, "bell_spectrum.npz")

    norm = dict(np.load(norm_path, allow_pickle=True))
    # Convert 0-d arrays to scalars
    for k, v in norm.items():
        if isinstance(v, np.ndarray) and v.ndim == 0:
            norm[k] = float(v)

    bell_data = np.load(bell_path, allow_pickle=True)
    norm["bell_spectrum"] = dict(zip(
        bell_data["freqs"].astype(int),
        bell_data["spl"].astype(float),
    ))

    return norm


# ═══════════════════════════════════════════════════════════════
# INFERENCE
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def predict_heatmap(
    model,
    bell_x_px: float,
    bell_y_px: float,
    source_db: float,
    freq_hz: float,
    norm: dict,
    sdf_image: np.ndarray,
    resolution: int = 150,
    device: str = "cuda",
):
    """
    Predict SPL heatmap for a given bell position, strength, and frequency.

    Parameters
    ----------
    model : FourierNetArch
    bell_x_px, bell_y_px : float
        Bell position in pixel coordinates.
    source_db : float
        Source SPL in dB at this frequency.
    freq_hz : float
        Frequency in Hz.
    norm : dict
        Normalisation parameters.
    resolution : int
        Grid resolution for heatmap.
    device : str

    Returns
    -------
    x_grid, y_grid : np.ndarray (resolution, resolution)
        Pixel coordinates of the grid.
    u_db : np.ndarray (resolution, resolution)
        Predicted SPL in dB.
    """
    W = norm["W"]
    H = norm["H"]

    # Normalise inputs
    bell_x_norm = bell_x_px / W
    bell_y_norm = bell_y_px / H
    s0_norm = np.clip((source_db - norm["s0_min"]) / norm["s0_range"], 0, 1)
    f_norm = np.clip(
        (np.log10(max(freq_hz, 1.0)) - LOG_F_MIN) / (LOG_F_MAX - LOG_F_MIN),
        0, 1,
    )

    # Create grid
    xs = np.linspace(0.01, 0.99, resolution, dtype=np.float32)
    ys = np.linspace(0.01, 0.99, resolution, dtype=np.float32)
    xv, yv = np.meshgrid(xs, ys)
    n = xv.size

    # Sample SDF
    cols = np.clip((xv.ravel() * W).astype(int), 0, sdf_image.shape[1] - 1)
    rows = np.clip((yv.ravel() * H).astype(int), 0, sdf_image.shape[0] - 1)
    sdf_vals = sdf_image[rows, cols]

    # Build input tensor dict
    invar = {
        "x":   torch.tensor(xv.ravel().reshape(-1, 1), device=device),
        "y":   torch.tensor(yv.ravel().reshape(-1, 1), device=device),
        "x_s": torch.full((n, 1), bell_x_norm, device=device),
        "y_s": torch.full((n, 1), bell_y_norm, device=device),
        "S0":  torch.full((n, 1), s0_norm, device=device),
        "f":   torch.full((n, 1), f_norm, device=device),
        "sdf": torch.tensor(sdf_vals.reshape(-1, 1), device=device),
    }

    # Forward pass (in batches for memory)
    batch_size = 8192
    u_list = []
    alpha_list = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = {k: v[start:end] for k, v in invar.items()}
        out = model(batch)
        u_list.append(out["u"].cpu().numpy())
        alpha_list.append(out["alpha"].cpu().numpy())

    u_norm = np.concatenate(u_list).ravel()
    alpha_vals = np.concatenate(alpha_list).ravel()

    # De-normalize SPL
    u_db = u_norm * norm["u_range"] + norm["u_min"]

    # Reshape to grid
    x_grid = xv * W
    y_grid = yv * H
    u_db = u_db.reshape(resolution, resolution)
    alpha_grid = alpha_vals.reshape(resolution, resolution)

    return x_grid, y_grid, u_db, alpha_grid


# ═══════════════════════════════════════════════════════════════
# VISUALISATION
# ═══════════════════════════════════════════════════════════════

def plot_heatmap(
    x_grid, y_grid, u_db, alpha_grid,
    sdf: np.ndarray,
    bell_x_px: float, bell_y_px: float,
    freq_hz: float, source_db: float,
    output_path: str,
    norm: dict,
):
    """Plot SPL heatmap overlaid on floor plan SDF."""
    W = norm["W"]
    H = norm["H"]

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # ── Left: SPL Heatmap ───────────────────────────────────────
    ax = axes[0]

    # SDF background (grayscale floor plan)
    max_dist = np.max(np.abs(sdf))
    sdf_vis = ((sdf / max_dist) + 1.0) / 2.0
    ax.imshow(sdf_vis, cmap="gray", extent=[0, W, H, 0], alpha=0.3)

    # SPL heatmap
    im = ax.pcolormesh(
        x_grid, y_grid, u_db,
        cmap="jet", shading="auto", alpha=0.8,
    )
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.1)
    plt.colorbar(im, cax=cax, label="SPL (dB)")

    # Bell marker
    ax.plot(bell_x_px, bell_y_px, "w*", markersize=20, markeredgecolor="k", markeredgewidth=1.5)
    ax.set_title(f"SPL Heatmap — f={freq_hz:.0f} Hz, S₀={source_db:.1f} dB", fontsize=14)
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)

    # ── Right: Absorption coefficient ───────────────────────────
    ax2 = axes[1]
    ax2.imshow(sdf_vis, cmap="gray", extent=[0, W, H, 0], alpha=0.3)
    im2 = ax2.pcolormesh(
        x_grid, y_grid, alpha_grid,
        cmap="hot", shading="auto", alpha=0.8,
    )
    divider2 = make_axes_locatable(ax2)
    cax2 = divider2.append_axes("right", size="3%", pad=0.1)
    plt.colorbar(im2, cax=cax2, label="α (absorption)")
    ax2.plot(bell_x_px, bell_y_px, "w*", markersize=20, markeredgecolor="k", markeredgewidth=1.5)
    ax2.set_title(f"Absorption Coefficient — f={freq_hz:.0f} Hz", fontsize=14)
    ax2.set_xlabel("X (pixels)")
    ax2.set_ylabel("Y (pixels)")
    ax2.set_xlim(0, W)
    ax2.set_ylim(H, 0)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved heatmap: {output_path}")


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Inference for trained PINN Acoustic Bell model",
    )
    p.add_argument("--bell_x", type=float, required=True,
                   help="Bell X position in pixel coordinates (0–3014)")
    p.add_argument("--bell_y", type=float, required=True,
                   help="Bell Y position in pixel coordinates (0–1451)")
    p.add_argument("--source_db", type=float, required=True,
                   help="Source SPL at the specified frequency (dB)")
    p.add_argument("--freq", type=str, required=True,
                   help="Frequency in Hz (e.g. 1000) or 'all' for all bands")
    p.add_argument("--resolution", type=int, default=150,
                   help="Heatmap grid resolution (default: 150)")
    p.add_argument("--checkpoint_dir", type=str,
                   default="outputs/pinn_acoustic",
                   help="Directory containing trained model checkpoint")
    p.add_argument("--sdf_path", type=str,
                   default="../sdf_slice_z2.25.tif",
                   help="Path to SDF TIFF file")
    p.add_argument("--output_dir", type=str, default="inference_results",
                   help="Directory for output files")
    p.add_argument("--device", type=str, default="cuda",
                   help="Device (cuda or cpu)")
    return p.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load model and normalisation
    model = load_model(args.checkpoint_dir, device=args.device)
    norm = load_norm_params(args.checkpoint_dir)

    # Load SDF for visualisation
    sdf = tifffile.imread(args.sdf_path).astype(np.float32)
    logger.info(f"SDF shape: {sdf.shape}")

    # Determine frequencies to run
    if args.freq.lower() == "all":
        freqs_to_run = FREQ_BANDS_HZ.tolist()
    else:
        freqs_to_run = [float(args.freq)]

    # Run inference for each frequency
    all_results = []
    for freq_hz in freqs_to_run:
        logger.info(f"Predicting for freq={freq_hz:.0f} Hz, "
                    f"bell=({args.bell_x:.1f}, {args.bell_y:.1f}), "
                    f"S0={args.source_db:.1f} dB")

        x_grid, y_grid, u_db, alpha_grid = predict_heatmap(
            model=model,
            bell_x_px=args.bell_x,
            bell_y_px=args.bell_y,
            source_db=args.source_db,
            freq_hz=freq_hz,
            norm=norm,
            sdf_image=sdf,
            resolution=args.resolution,
            device=args.device,
        )

        # Save heatmap plot
        out_png = os.path.join(
            args.output_dir,
            f"spl_heatmap_{freq_hz:.0f}hz_bell_{args.bell_x:.0f}_{args.bell_y:.0f}.png",
        )
        plot_heatmap(
            x_grid, y_grid, u_db, alpha_grid,
            sdf, args.bell_x, args.bell_y,
            freq_hz, args.source_db,
            out_png, norm,
        )

        # Save CSV of predictions
        out_csv = os.path.join(
            args.output_dir,
            f"spl_pred_{freq_hz:.0f}hz_bell_{args.bell_x:.0f}_{args.bell_y:.0f}.csv",
        )
        df_out = pd.DataFrame({
            "x_px": x_grid.ravel(),
            "y_px": y_grid.ravel(),
            "spl_db": u_db.ravel(),
            "alpha": alpha_grid.ravel(),
        })
        df_out.to_csv(out_csv, index=False)
        logger.info(f"Saved predictions CSV: {out_csv}")

        all_results.append({
            "freq_hz": freq_hz,
            "spl_mean": float(u_db.mean()),
            "spl_max": float(u_db.max()),
            "spl_min": float(u_db.min()),
        })

    # Summary
    logger.info("\n" + "=" * 50)
    logger.info("INFERENCE SUMMARY")
    logger.info("=" * 50)
    logger.info(f"Bell position: ({args.bell_x:.1f}, {args.bell_y:.1f}) px")
    logger.info(f"Source SPL: {args.source_db:.1f} dB")
    for r in all_results:
        logger.info(
            f"  {r['freq_hz']:>7.0f} Hz: "
            f"mean={r['spl_mean']:.1f} dB, "
            f"max={r['spl_max']:.1f} dB, "
            f"min={r['spl_min']:.1f} dB"
        )
    logger.info(f"\nOutputs saved to: {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
