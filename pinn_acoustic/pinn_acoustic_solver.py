#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
PINN Acoustic Bell Sound Propagation Solver
============================================
Uses NVIDIA PhysicsNemo (physicsnemo.sym) to train a physics-informed neural
network that models steady-state indoor sound propagation from a bell source.

Parameterised inputs (changeable after training):
    x, y      — receiver position   (pixel-space, normalised to [0,1])
    x_s, y_s  — source position     (pixel-space, normalised to [0,1])
    S0        — source SPL at freq  (dB, normalised to [0,1])
    f         — frequency           (Hz,  normalised via log-scale to [0,1])

Output:
    u         — predicted SPL (dB) at receiver for the given source + freq

Physics constraints:
    1. Acoustic diffusion PDE : ∇²u − α(sdf,f)·u = 0  (interior)
    2. Wall Dirichlet         : u ≈ 0 where SDF < 0    (inside walls)
    3. Robin / impedance BC   : ∂u/∂n + Z(f)·u = 0     (wall surface, SDF ≈ 0)
    4. Free-field decay       : SPL ≈ S0 − 20·log10(r) (soft regulariser)
"""

from __future__ import annotations

import os
import sys
import logging

import numpy as np
import pandas as pd
import tifffile
from sympy import Symbol, Function, Number, exp, log, sqrt, Abs, pi

import torch

import physicsnemo.sym

import hydra
from omegaconf import DictConfig

from physicsnemo.sym.hydra import to_absolute_path
from physicsnemo.sym.hydra.config import register_physicsnemo_configs

from physicsnemo.sym.solver import Solver
from physicsnemo.sym.domain import Domain
from physicsnemo.sym.key import Key
from physicsnemo.sym.node import Node

# Architecture
from physicsnemo.sym.models.fourier_net import FourierNetArch
from physicsnemo.sym.models.fully_connected import FullyConnectedArch
from physicsnemo.sym.models.activation import Activation

# PDE base
from physicsnemo.sym.eq.pde import PDE

# Constraints
from physicsnemo.sym.domain.constraint import PointwiseConstraint

# Inferencer
from physicsnemo.sym.domain.inferencer import PointwiseInferencer

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════

# 24 standard 1/3-octave frequency bands in the data (Hz)
FREQ_BANDS_HZ = np.array([
    100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
    1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000,
    6300, 8000, 10000, 12500, 16000,
])

# Corresponding CSV column names
FREQ_COL_NAMES = [f"leq_{f}hz_db" for f in FREQ_BANDS_HZ]

# Normalisation constants
LOG_F_MIN = np.log10(100.0)    # log10(100)  = 2.0
LOG_F_MAX = np.log10(16000.0)  # log10(16000) ≈ 4.204


# ═══════════════════════════════════════════════════════════════
# CUSTOM PDE:  Acoustic Diffusion Equation
# ═══════════════════════════════════════════════════════════════

class AcousticDiffusionEquation(PDE):
    """
    Acoustic energy diffusion equation:
        ∇²u - α·u = 0
    where u is the normalized SPL (energy proxy) and α is the absorption.
    """
    name = "AcousticDiffusion"

    def __init__(self, W=3014, H=1451, pixel_density=25):
        x = Symbol("x")
        y = Symbol("y")
        
        # We only need x and y for derivatives
        input_variables = {"x": x, "y": y}
        
        u = Function("u")(*input_variables)
        alpha = Function("alpha")(*input_variables)
        
        Lx = W / pixel_density
        Ly = H / pixel_density
        
        self.equations = {}
        self.equations["diffusion"] = (
            (1.0 / (Lx**2)) * u.diff(x, 2) + 
            (1.0 / (Ly**2)) * u.diff(y, 2) - 
            (alpha * u)
        )




# ═══════════════════════════════════════════════════════════════
# DATA LOADING & PREPROCESSING
# ═══════════════════════════════════════════════════════════════

def load_and_unpivot_data(cfg: DictConfig):
    """
    Load sensor data + bell profile data, unpivot frequency columns
    into long format, and normalise all inputs to [0,1].

    Returns
    -------
    data : dict of np.ndarray, each shape (N, 1)
        Keys: x, y, x_s, y_s, S0, f, u
    norm : dict
        Normalisation parameters for de-normalising at inference.
    """
    sensor_csv = to_absolute_path(cfg.custom.sensor_csv)
    bell_csv = to_absolute_path(cfg.custom.bell_profile_csv)

    W = float(cfg.custom.sdf_width)
    H = float(cfg.custom.sdf_height)

    # ── 1. Load bell profile (source spectrum at the bell) ──────
    bell_df = pd.read_csv(bell_csv)
    # Use peak phase (loudest) as the reference source profile
    bell_peak = bell_df[bell_df["phase"] == "peak"].iloc[0]
    bell_x_px = float(bell_peak["X"])
    bell_y_px = float(bell_peak["Y"])

    # Source SPL per frequency band
    bell_spectrum = {}
    for f_hz, col in zip(FREQ_BANDS_HZ, FREQ_COL_NAMES):
        bell_spectrum[f_hz] = float(bell_peak[col])

    logger.info(f"Bell location (pixel): ({bell_x_px:.1f}, {bell_y_px:.1f})")
    logger.info(f"Bell peak broadband SPL: {float(bell_peak['leq_mean_db']):.1f} dB")

    # ── 2. Load sensor data ─────────────────────────────────────
    sensor_df = pd.read_csv(sensor_csv)

    # Drop rows without valid coordinates
    sensor_df = sensor_df.dropna(subset=["X", "Y"])
    logger.info(f"Sensor data: {len(sensor_df)} rows from {sensor_df['source'].nunique()} routes")

    # ── 3. Unpivot: wide freq columns → long format ────────────
    # For each row, for each frequency band, create a sample:
    #   (x, y, x_s, y_s, S0_at_f, f) → u_measured_at_f

    all_x = []
    all_y = []
    all_xs = []
    all_ys = []
    all_s0 = []
    all_f = []
    all_u = []

    x_vals = sensor_df["X"].values
    y_vals = sensor_df["Y"].values

    for f_hz, col in zip(FREQ_BANDS_HZ, FREQ_COL_NAMES):
        if col not in sensor_df.columns:
            logger.warning(f"Column {col} not found, skipping")
            continue

        u_vals = sensor_df[col].values
        valid = ~np.isnan(u_vals)
        n_valid = valid.sum()

        all_x.append(x_vals[valid])
        all_y.append(y_vals[valid])
        all_xs.append(np.full(n_valid, bell_x_px))
        all_ys.append(np.full(n_valid, bell_y_px))
        all_s0.append(np.full(n_valid, bell_spectrum.get(f_hz, 0.0)))
        all_f.append(np.full(n_valid, float(f_hz)))
        all_u.append(u_vals[valid])

    x_all = np.concatenate(all_x)
    y_all = np.concatenate(all_y)
    xs_all = np.concatenate(all_xs)
    ys_all = np.concatenate(all_ys)
    s0_all = np.concatenate(all_s0)
    f_all = np.concatenate(all_f)
    u_all = np.concatenate(all_u)

    n_total = len(x_all)
    logger.info(f"Total training samples after unpivot: {n_total:,}")

    # ── 4. Normalise to [0, 1] ──────────────────────────────────

    # Spatial: divide by image dimensions
    x_norm = x_all / W
    y_norm = y_all / H
    xs_norm = xs_all / W
    ys_norm = ys_all / H

    # Source strength: normalise by max observed source SPL
    s0_max = max(bell_spectrum.values())
    s0_min = min(bell_spectrum.values())
    s0_range = max(s0_max - s0_min, 1.0)
    s0_norm = (s0_all - s0_min) / s0_range

    # Frequency: log-scale normalisation
    f_norm = (np.log10(f_all) - LOG_F_MIN) / (LOG_F_MAX - LOG_F_MIN)

    # SPL output: normalise by data range for stable training
    u_min = float(u_all.min())
    u_max = float(u_all.max())
    u_range = max(u_max - u_min, 1.0)
    u_norm = (u_all - u_min) / u_range

    # Pack as (N, 1) arrays for PhysicsNeMo
    data = {
        "x":   x_norm.reshape(-1, 1).astype(np.float32),
        "y":   y_norm.reshape(-1, 1).astype(np.float32),
        "x_s": xs_norm.reshape(-1, 1).astype(np.float32),
        "y_s": ys_norm.reshape(-1, 1).astype(np.float32),
        "S0":  s0_norm.reshape(-1, 1).astype(np.float32),
        "f":   f_norm.reshape(-1, 1).astype(np.float32),
        "u":   u_norm.reshape(-1, 1).astype(np.float32),
    }

    norm = {
        "W": W, "H": H,
        "s0_min": s0_min, "s0_range": s0_range,
        "u_min": u_min, "u_range": u_range,
        "bell_x_px": bell_x_px, "bell_y_px": bell_y_px,
        "bell_spectrum": bell_spectrum,
    }

    return data, norm


def load_sdf(cfg: DictConfig):
    """Load the SDF TIFF and return as normalised float32 array."""
    sdf_path = to_absolute_path(cfg.custom.sdf_tif)
    sdf = tifffile.imread(sdf_path).astype(np.float32)
    logger.info(f"SDF loaded: shape={sdf.shape}, min={sdf.min():.3f}, max={sdf.max():.3f}")
    return sdf


def sample_sdf_at_points(sdf: np.ndarray, x_norm: np.ndarray, y_norm: np.ndarray,
                          W: float, H: float) -> np.ndarray:
    """
    Look up SDF values at given normalised (x, y) points via nearest-neighbor.
    x_norm, y_norm ∈ [0, 1].  Returns array of SDF values.
    """
    cols = np.clip((x_norm * W).astype(int), 0, sdf.shape[1] - 1)
    rows = np.clip((y_norm * H).astype(int), 0, sdf.shape[0] - 1)
    return sdf[rows, cols]


def generate_collocation_points(
    sdf: np.ndarray,
    cfg: DictConfig,
    norm: dict,
):
    """
    Generate collocation points for PDE and wall constraints.

    Returns
    -------
    pde_pts : dict   — interior points where SDF > 0 (open space)
    wall_pts : dict  — points where SDF < -0.05 (inside walls)
    surface_pts : dict — points where |SDF| < threshold (wall surface, for Robin BC)
    """
    W = norm["W"]
    H = norm["H"]

    n_pde = cfg.custom.n_collocation_pde
    n_wall = cfg.custom.n_collocation_wall

    rng = np.random.default_rng(42)

    # ── Sample random points in domain ──────────────────────────
    # Over-sample, then filter by SDF sign
    n_oversample = n_pde * 3
    x_rand = rng.uniform(0, 1, n_oversample).astype(np.float32)
    y_rand = rng.uniform(0, 1, n_oversample).astype(np.float32)
    sdf_vals = sample_sdf_at_points(sdf, x_rand, y_rand, W, H)

    # Interior: SDF > 0.1 (well inside open space)
    interior_mask = sdf_vals > 0.1
    idx_int = np.where(interior_mask)[0]
    if len(idx_int) > n_pde:
        idx_int = rng.choice(idx_int, n_pde, replace=False)
    x_int = x_rand[idx_int]
    y_int = y_rand[idx_int]

    # Wall interior: SDF < -0.05 (inside walls)
    wall_mask = sdf_vals < -0.05
    idx_wall = np.where(wall_mask)[0]
    if len(idx_wall) > n_wall:
        idx_wall = rng.choice(idx_wall, n_wall, replace=False)
    elif len(idx_wall) < 100:
        # Very few wall points — sample more aggressively
        n_extra = n_wall * 5
        x_extra = rng.uniform(0, 1, n_extra).astype(np.float32)
        y_extra = rng.uniform(0, 1, n_extra).astype(np.float32)
        sdf_extra = sample_sdf_at_points(sdf, x_extra, y_extra, W, H)
        wall_mask_extra = sdf_extra < -0.05
        idx_wall = np.where(wall_mask_extra)[0][:n_wall]
        x_wall_arr = x_extra[idx_wall]
        y_wall_arr = y_extra[idx_wall]
    x_wall_arr = x_rand[idx_wall] if len(idx_wall) > 0 else np.array([], dtype=np.float32)
    y_wall_arr = y_rand[idx_wall] if len(idx_wall) > 0 else np.array([], dtype=np.float32)

    # Wall surface: |SDF| < 0.15 (near wall surface for Robin BC)
    surface_mask = np.abs(sdf_vals) < 0.15
    idx_surf = np.where(surface_mask)[0]
    n_surf = min(len(idx_surf), n_wall)
    if len(idx_surf) > n_surf:
        idx_surf = rng.choice(idx_surf, n_surf, replace=False)
    x_surf = x_rand[idx_surf]
    y_surf = y_rand[idx_surf]

    # For PDE and wall constraints, we also need source params and frequency.
    # We sample these uniformly to encourage generalisation.
    def add_source_and_freq(x_arr, y_arr, rng):
        n = len(x_arr)
        if n == 0:
            return {}

        # Source position: uniform in the open-space region
        xs = rng.uniform(0.1, 0.9, n).astype(np.float32)
        ys = rng.uniform(0.1, 0.9, n).astype(np.float32)

        # Source strength: uniform [0, 1] normalised
        s0 = rng.uniform(0.0, 1.0, n).astype(np.float32)

        # Frequency: uniform [0, 1] normalised (log-scale)
        f = rng.uniform(0.0, 1.0, n).astype(np.float32)

        # Sample SDF at points to provide as an input feature
        sdf_pts = sample_sdf_at_points(sdf, x_arr, y_arr, W, H)

        return {
            "x": x_arr.reshape(-1, 1),
            "y": y_arr.reshape(-1, 1),
            "x_s": xs.reshape(-1, 1),
            "y_s": ys.reshape(-1, 1),
            "S0": s0.reshape(-1, 1),
            "f": f.reshape(-1, 1),
            "sdf": sdf_pts.reshape(-1, 1),
        }

    pde_pts = add_source_and_freq(x_int, y_int, rng)
    wall_pts = add_source_and_freq(x_wall_arr, y_wall_arr, rng)
    surface_pts = add_source_and_freq(x_surf, y_surf, rng)

    logger.info(f"Collocation points — PDE interior: {len(x_int)}, "
                f"wall interior: {len(x_wall_arr)}, wall surface: {len(x_surf)}")

    return pde_pts, wall_pts, surface_pts


def make_inference_grid(sdf: np.ndarray, cfg: DictConfig, norm: dict,
                         bell_x_norm: float, bell_y_norm: float,
                         s0_norm: float, f_norm: float,
                         resolution: int = 150):
    """
    Create a uniform grid over the floor plan for inference.
    Returns dict of (N, 1) numpy arrays.
    """
    xs = np.linspace(0.01, 0.99, resolution, dtype=np.float32)
    ys = np.linspace(0.01, 0.99, resolution, dtype=np.float32)
    xv, yv = np.meshgrid(xs, ys)

    n = xv.size
    # Add SDF feature for inference grid
    sdf_vals = sample_sdf_at_points(sdf, xv.ravel(), yv.ravel(), norm["W"], norm["H"])

    return {
        "x":   xv.ravel().reshape(-1, 1),
        "y":   yv.ravel().reshape(-1, 1),
        "x_s": np.full((n, 1), bell_x_norm, dtype=np.float32),
        "y_s": np.full((n, 1), bell_y_norm, dtype=np.float32),
        "S0":  np.full((n, 1), s0_norm, dtype=np.float32),
        "f":   np.full((n, 1), f_norm, dtype=np.float32),
        "sdf": sdf_vals.reshape(-1, 1),
    }





# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

@physicsnemo.sym.main(config_path="conf", config_name="config")
def main(cfg: DictConfig):
    logger.info("=" * 60)
    logger.info("  PINN Acoustic Bell Solver — PhysicsNeMo")
    logger.info("=" * 60)

    # ── 1. Load data ────────────────────────────────────────────
    data, norm = load_and_unpivot_data(cfg)
    sdf = load_sdf(cfg)

    # Save normalisation params for inference
    os.makedirs(cfg.network_dir, exist_ok=True)
    np.savez(
        os.path.join(cfg.network_dir, "norm_params.npz"),
        **{k: v for k, v in norm.items() if not isinstance(v, dict)},
    )
    # Save bell spectrum separately
    np.savez(
        os.path.join(cfg.network_dir, "bell_spectrum.npz"),
        freqs=np.array(list(norm["bell_spectrum"].keys())),
        spl=np.array(list(norm["bell_spectrum"].values())),
    )

    # ── 2. Define neural network architecture ───────────────────
    input_keys = [
        Key("x"), Key("y"),      # receiver position
        Key("x_s"), Key("y_s"),  # source position (parameterised)
        Key("S0"),               # source strength (parameterised)
        Key("f"),                # frequency (parameterised)
        Key("sdf"),              # geometry feature
    ]
    output_keys = [
        Key("u"),          # Normalized SPL
        Key("alpha"),      # Absorption coefficient
    ]

    # FourierNet: Fourier features on spatial coords (x, y);
    # standard encoding on parameters (x_s, y_s, S0, f)
    acoustic_net = FourierNetArch(
        input_keys=input_keys,
        output_keys=output_keys,
        frequencies=("axis", [i for i in range(10)]),
        frequencies_params=("axis", [i for i in range(10)]),
        layer_size=256,
        nr_layers=6,
        skip_connections=True,
        activation_fn=Activation.SILU,
    )

    nodes = [acoustic_net.make_node(name="acoustic_net")]
    
    acoustic_eq = AcousticDiffusionEquation(
        W=norm["W"], H=norm["H"], pixel_density=cfg.custom.pixel_density
    )
    nodes += acoustic_eq.make_nodes()

    # ── 3. Create PDE nodes ─────────────────────────────────────
    pde_nodes = acoustic_eq.make_nodes()
    nodes += pde_nodes

    # ── 4. Set up domain with constraints ───────────────────────
    domain = Domain()

    # ── 4a. DATA CONSTRAINT: fit u to sensor measurements ───────
    # Split data into invar (inputs) and outvar (target)
    invar_data = {k: data[k] for k in ["x", "y", "x_s", "y_s", "S0", "f"]}
    invar_data["sdf"] = sample_sdf_at_points(
        sdf, data["x"].ravel(), data["y"].ravel(), norm["W"], norm["H"]
    ).reshape(-1, 1)
    outvar_data = {"u": data["u"]}

    data_constraint = PointwiseConstraint.from_numpy(
        nodes=nodes,
        invar=invar_data,
        outvar=outvar_data,
        batch_size=cfg.custom.batch_size_data,
        lambda_weighting={"u": np.ones_like(data["u"]) * 10.0},
    )
    domain.add_constraint(data_constraint, "data_constraint")

    # ── 4b. PDE RESIDUAL CONSTRAINT: enforce physics in open space
    pde_pts, wall_pts, surface_pts = generate_collocation_points(sdf, cfg, norm)

    if pde_pts:
        pde_constraint = PointwiseConstraint.from_numpy(
            nodes=nodes,
            invar=pde_pts,
            outvar={
                "diffusion": np.zeros((len(pde_pts["x"]), 1), dtype=np.float32),
            },
            batch_size=cfg.custom.batch_size_pde,
            lambda_weighting={
                "diffusion": np.ones((len(pde_pts["x"]), 1), dtype=np.float32) * 1.0,
            },
        )
        domain.add_constraint(pde_constraint, "pde_residual")

    # ── 4c. WALL DIRICHLET: u ≈ 0 inside walls (SDF < 0) ───────
    if wall_pts and len(wall_pts.get("x", [])) > 0:
        wall_constraint = PointwiseConstraint.from_numpy(
            nodes=nodes,
            invar=wall_pts,
            outvar={
                "u": np.zeros((len(wall_pts["x"]), 1), dtype=np.float32),
            },
            batch_size=min(cfg.custom.batch_size_wall, len(wall_pts["x"])),
            lambda_weighting={
                "u": np.ones((len(wall_pts["x"]), 1), dtype=np.float32) * 5.0,
            },
        )
        domain.add_constraint(wall_constraint, "wall_dirichlet")

    # ── 4d. SOURCE CONSTRAINT: Free-Field Decay near Bell ───────
    # We create a dense cloud of points exactly around the bell to enforce u ≈ S0
    n_src = 1000
    
    # Default inference / source position
    bell_x_norm = norm["bell_x_px"] / norm["W"]
    bell_y_norm = norm["bell_y_px"] / norm["H"]

    src_pts = {
        "x": np.full((n_src, 1), bell_x_norm, dtype=np.float32),
        "y": np.full((n_src, 1), bell_y_norm, dtype=np.float32),
        "x_s": np.full((n_src, 1), bell_x_norm, dtype=np.float32),
        "y_s": np.full((n_src, 1), bell_y_norm, dtype=np.float32),
    }
    
    # We want these points to span all frequencies and all source strengths
    rng = np.random.default_rng(99)
    src_pts["f"] = rng.uniform(0.0, 1.0, n_src).astype(np.float32).reshape(-1, 1)
    src_pts["S0"] = rng.uniform(0.0, 1.0, n_src).astype(np.float32).reshape(-1, 1)
    src_pts["sdf"] = sample_sdf_at_points(sdf, src_pts["x"].ravel(), src_pts["y"].ravel(), norm["W"], norm["H"]).reshape(-1, 1)
    
    # Target is u_norm = S0_norm (at the source, the energy is maximal)
    src_constraint = PointwiseConstraint.from_numpy(
        nodes=nodes,
        invar=src_pts,
        outvar={
            "u": src_pts["S0"]
        },
        batch_size=n_src,
        lambda_weighting={
            "u": np.ones((n_src, 1), dtype=np.float32) * 50.0, # High weight for the source singularity!
        },
    )
    domain.add_constraint(src_constraint, "source_condition")

    # ── 5. INFERENCER: generate SPL heatmaps ────────────────────

    # 1000 Hz normalised
    f_1k_norm = (np.log10(1000.0) - LOG_F_MIN) / (LOG_F_MAX - LOG_F_MIN)
    # Source strength at 1000 Hz
    s0_1k = norm["bell_spectrum"].get(1000, 70.0)
    s0_1k_norm = (s0_1k - norm["s0_min"]) / norm["s0_range"]

    infer_grid = make_inference_grid(
        sdf, cfg, norm,
        bell_x_norm=bell_x_norm,
        bell_y_norm=bell_y_norm,
        s0_norm=s0_1k_norm,
        f_norm=f_1k_norm,
        resolution=150,
    )

    inferencer = PointwiseInferencer(
        nodes=nodes,
        invar=infer_grid,
        output_names=["u", "alpha"],
        batch_size=4096,
    )
    domain.add_inferencer(inferencer, "spl_heatmap_1000hz")

    # Also add a low-frequency inferencer (200 Hz)
    f_200_norm = (np.log10(200.0) - LOG_F_MIN) / (LOG_F_MAX - LOG_F_MIN)
    s0_200 = norm["bell_spectrum"].get(200, 65.0)
    s0_200_norm = (s0_200 - norm["s0_min"]) / norm["s0_range"]

    infer_grid_200 = make_inference_grid(
        sdf, cfg, norm,
        bell_x_norm=bell_x_norm,
        bell_y_norm=bell_y_norm,
        s0_norm=s0_200_norm,
        f_norm=f_200_norm,
        resolution=150,
    )
    inferencer_200 = PointwiseInferencer(
        nodes=nodes,
        invar=infer_grid_200,
        output_names=["u", "alpha"],
        batch_size=4096,
    )
    domain.add_inferencer(inferencer_200, "spl_heatmap_200hz")

    # ── 6. Create solver and train ──────────────────────────────
    solver = Solver(cfg, domain)

    logger.info("Starting training...")
    solver.solve()
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
