import glob
import os

import numpy as np
import pandas as pd
import trimesh

KNOWN_SOURCE = (20.0, 0.0)


def load_training_data(preprocessed_dir="Preprocessed_Datasets"):
    csv_files = glob.glob(os.path.join(preprocessed_dir, "*_track.csv"))
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

    src_x = np.full(len(df), KNOWN_SOURCE[0], dtype=np.float32)
    src_y = np.full(len(df), KNOWN_SOURCE[1], dtype=np.float32)
    recv_x = df["X"].to_numpy(np.float32)
    recv_y = df["Y"].to_numpy(np.float32)
    t      = (df["segment"] * 60.0).to_numpy(np.float32)
    freq   = df["band"].to_numpy(np.float32)
    w      = (10 ** (df["spl"].to_numpy(np.float32) / 10.0) / 1e6)

    # Source and receiver share the same spatial normalisation
    all_x = np.concatenate([src_x, recv_x])
    all_y = np.concatenate([src_y, recv_y])
    x_mean, x_std = all_x.mean(), all_x.std()
    y_mean, y_std = all_y.mean(), all_y.std()
    t_mean, t_std = t.mean(), t.std()
    f_mean, f_std = freq.mean(), freq.std()
    w_mean, w_std = w.mean(), w.std()

    def norm(a, m, s):
        return ((a - m) / (s + 1e-8)).reshape(-1, 1)

    stats = dict(
        x_mean=x_mean, x_std=x_std,
        y_mean=y_mean, y_std=y_std,
        t_mean=t_mean, t_std=t_std,
        f_mean=f_mean, f_std=f_std,
        w_mean=w_mean, w_std=w_std,
    )

    return {
        "src_x":  norm(src_x,  x_mean, x_std),
        "src_y":  norm(src_y,  y_mean, y_std),
        "recv_x": norm(recv_x, x_mean, x_std),
        "recv_y": norm(recv_y, y_mean, y_std),
        "t":      norm(t,      t_mean, t_std),
        "freq":   norm(freq,   f_mean, f_std),
        "w":      norm(w,      w_mean, w_std),
        "stats":  stats,
    }


def load_boundary_from_stl(stl_path="Twin_006.stl", z_height=2.6, num_samples=2000):
    mesh = trimesh.load(stl_path)
    segments, face_indices = trimesh.intersections.mesh_plane(
        mesh,
        plane_normal=[0, 0, 1],
        plane_origin=[0, 0, z_height],
        return_faces=True,
    )

    if segments is None or len(segments) == 0:
        raise ValueError(f"No mesh intersection found at z={z_height}")

    p1 = segments[:, 0, :2]
    vecs = segments[:, 1, :2] - p1
    lengths = np.linalg.norm(vecs, axis=1)

    normals_2d = mesh.face_normals[face_indices][:, :2]
    xy_mag = np.linalg.norm(normals_2d, axis=1)

    # Drop near-zero length segments and horizontal faces (floors/ceilings)
    mask = (lengths > 1e-6) & (xy_mag > 1e-3)
    p1, vecs, lengths, normals_2d = p1[mask], vecs[mask], lengths[mask], normals_2d[mask]
    normals_2d = normals_2d / np.linalg.norm(normals_2d, axis=1, keepdims=True)

    # Sample points proportional to wall segment length
    probs = lengths / lengths.sum()
    idx = np.random.choice(len(p1), size=num_samples, p=probs)
    t_rand = np.random.rand(num_samples, 1)

    points  = (p1[idx] + t_rand * vecs[idx]).astype(np.float32)
    normals = normals_2d[idx].astype(np.float32)

    valid = np.isfinite(points).all(axis=1) & np.isfinite(normals).all(axis=1)
    return points[valid], normals[valid]
