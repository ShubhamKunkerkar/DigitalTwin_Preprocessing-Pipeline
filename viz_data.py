"""
Helpers: spatial bounds, measured sensors, STL floor outline.
"""

from __future__ import annotations

import os
import glob
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import trimesh
except ImportError:
    trimesh = None

from inference import segment_to_training_time, FREQ_BANDS_HZ

PREPROCESSED_DIR = "Preprocessed_Datasets"
DEFAULT_STL = "Twin_006.stl"
DEFAULT_Z = 2.6


def load_spatial_bounds(
    preprocessed_dir: str = PREPROCESSED_DIR,
    padding: float = 1.0,
) -> Dict[str, float]:
    csv_files = glob.glob(os.path.join(preprocessed_dir, "*_track.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No *_track.csv in {preprocessed_dir}")

    dfs = [pd.read_csv(f) for f in csv_files]
    df = pd.concat(dfs, ignore_index=True)

    return {
        "x_min": float(df["X"].min()) - padding,
        "x_max": float(df["X"].max()) + padding,
        "y_min": float(df["Y"].min()) - padding,
        "y_max": float(df["Y"].max()) + padding,
        "t_seconds_max": float(df["t_seconds"].max()),
        "segment_max": int(df["segment"].max()),
    }


def load_sensor_tracks(
    preprocessed_dir: str = PREPROCESSED_DIR,
) -> Dict[str, pd.DataFrame]:
    """Per-room long-format tracks keyed by room name."""
    tracks = {}
    for path in glob.glob(os.path.join(preprocessed_dir, "*_track.csv")):
        name = os.path.basename(path).replace("_track.csv", "")
        tracks[name] = pd.read_csv(path)
    return tracks


def filter_measurements(
    df: pd.DataFrame,
    segment: int,
    freq_hz: float,
) -> pd.DataFrame:
    return df[(df["segment"] == segment) & (df["band"] == freq_hz)].copy()


def stl_wall_segments_2d(
    stl_path: str = DEFAULT_STL,
    z_height: float = DEFAULT_Z,
) -> Optional[List[Tuple[np.ndarray, np.ndarray]]]:
    """
    Returns list of (N,2) polyline segments for Plotly scatter lines.
    None if STL missing or trimesh unavailable.
    """
    if trimesh is None or not os.path.isfile(stl_path):
        return None

    mesh = trimesh.load(stl_path)
    segments, face_indices = trimesh.intersections.mesh_plane(
        mesh,
        plane_normal=[0, 0, 1],
        plane_origin=[0, 0, z_height],
        return_faces=True,
    )
    if segments is None or len(segments) == 0:
        return None

    mesh_normals = mesh.face_normals[face_indices]
    lines = []
    for seg, n3 in zip(segments, mesh_normals):
        n2 = n3[:2]
        if np.linalg.norm(n2) < 1e-3:
            continue
        p1, p2 = seg[0, :2], seg[1, :2]
        if np.linalg.norm(p2 - p1) < 1e-6:
            continue
        lines.append((p1, p2))
    return lines