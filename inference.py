"""
Load acoustic_net_6d.pth and predict SPL on a receiver grid.
Time convention matches training: t_seconds = segment * 60.0
"""

from __future__ import annotations

import os
from typing import Dict, Tuple, Optional

import numpy as np
import torch

from physicsnemo.models.mlp.fully_connected import FullyConnected

# Must match training
DEFAULT_CKPT = "acoustic_net_6d.pth"
DEFAULT_SOURCE = (20.0, 0.0)  # KNOWN_SOURCE_X/Y in data_loader.py

FREQ_BANDS_HZ = [
    100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
    1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000,
    6300, 8000, 10000, 12500, 16000,
]


def segment_to_training_time(segment: float) -> float:
    """Same as data_loader: row['segment'] * 60.0"""
    return float(segment) * 60.0


def load_acoustic_model(
    ckpt_path: str = DEFAULT_CKPT,
    device: Optional[str] = None,
) -> Tuple[torch.nn.Module, Dict[str, float], str]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            "Train first (train_acoustic_pinn.py) or copy acoustic_net_6d.pth here."
        )

    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)

    stats = ckpt["norm_stats"]
    net = FullyConnected(
        in_features=6,
        out_features=1,
        num_layers=6,
        layer_size=256,
    )
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval().to(device)

    return net, stats, device


def _norm_spatial(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (x - mean) / (std + 1e-8)


def w_to_spl(w: np.ndarray) -> np.ndarray:
    """Inverse of data_loader: energy_density = 10^(spl/10) / 1e6"""
    w_pos = np.maximum(w, 1e-20)
    return 10.0 * np.log10(w_pos * 1e6)


def predict_spl_grid(
    net: torch.nn.Module,
    stats: Dict[str, float],
    src_x: float,
    src_y: float,
    recv_x_1d: np.ndarray,
    recv_y_1d: np.ndarray,
    t_sec: float,
    freq_hz: float,
    source_db_offset: float = 0.0,
    device: str = "cpu",
    batch_size: int = 8192,
) -> np.ndarray:
    """
    Predict SPL (dB) on a meshgrid built from 1D recv_x, recv_y arrays.
    Returns Z shape (len(recv_y_1d), len(recv_x_1d)).
    """
    RX, RY = np.meshgrid(recv_x_1d, recv_y_1d)
    rx_flat = RX.ravel().astype(np.float32)
    ry_flat = RY.ravel().astype(np.float32)
    n = rx_flat.shape[0]

    sx_n = _norm_spatial(np.array([src_x], dtype=np.float32), stats["src_x_mean"], stats["src_x_std"])
    sy_n = _norm_spatial(np.array([src_y], dtype=np.float32), stats["src_y_mean"], stats["src_y_std"])
    rx_n = _norm_spatial(rx_flat, stats["recv_x_mean"], stats["recv_x_std"])
    ry_n = _norm_spatial(ry_flat, stats["recv_y_mean"], stats["recv_y_std"])
    t_n = (t_sec - stats["t_mean"]) / (stats["t_std"] + 1e-8)
    f_n = (freq_hz - stats["f_mean"]) / (stats["f_std"] + 1e-8)

    spl_parts = []

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b = end - start

            inp = np.column_stack([
                np.full(b, sx_n[0], dtype=np.float32),
                np.full(b, sy_n[0], dtype=np.float32),
                rx_n[start:end],
                ry_n[start:end],
                np.full(b, t_n, dtype=np.float32),
                np.full(b, f_n, dtype=np.float32),
            ])

            x_t = torch.tensor(inp, dtype=torch.float32, device=device)
            w_norm = net(x_t).cpu().numpy().ravel()
            w = w_norm * stats["w_std"] + stats["w_mean"]
            spl = w_to_spl(w) + source_db_offset
            spl_parts.append(spl)

    spl_all = np.concatenate(spl_parts)
    return spl_all.reshape(RX.shape)


def predict_spl_at_points(
    net: torch.nn.Module,
    stats: Dict[str, float],
    src_x: float,
    src_y: float,
    recv_x: np.ndarray,
    recv_y: np.ndarray,
    t_sec: float,
    freq_hz: float,
    source_db_offset: float = 0.0,
    device: str = "cpu",
    batch_size: int = 8192,
) -> np.ndarray:
    """SPL at arbitrary (recv_x, recv_y) points, shape (N,)."""
    rx_flat = np.asarray(recv_x, dtype=np.float32).ravel()
    ry_flat = np.asarray(recv_y, dtype=np.float32).ravel()
    n = rx_flat.shape[0]

    sx_n = _norm_spatial(np.array([src_x], dtype=np.float32), stats["src_x_mean"], stats["src_x_std"])
    sy_n = _norm_spatial(np.array([src_y], dtype=np.float32), stats["src_y_mean"], stats["src_y_std"])
    rx_n = _norm_spatial(rx_flat, stats["recv_x_mean"], stats["recv_x_std"])
    ry_n = _norm_spatial(ry_flat, stats["recv_y_mean"], stats["recv_y_std"])
    t_n = (t_sec - stats["t_mean"]) / (stats["t_std"] + 1e-8)
    f_n = (freq_hz - stats["f_mean"]) / (stats["f_std"] + 1e-8)

    out = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b = end - start
            inp = np.column_stack([
                np.full(b, sx_n[0], dtype=np.float32),
                np.full(b, sy_n[0], dtype=np.float32),
                rx_n[start:end],
                ry_n[start:end],
                np.full(b, t_n, dtype=np.float32),
                np.full(b, f_n, dtype=np.float32),
            ])
            x_t = torch.tensor(inp, dtype=torch.float32, device=device)
            w_norm = net(x_t).cpu().numpy().ravel()
            w = w_norm * stats["w_std"] + stats["w_mean"]
            out.append(w_to_spl(w) + source_db_offset)

    return np.concatenate(out)