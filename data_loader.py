import pandas as pd
import numpy as np
import os
import glob
import trimesh

def load_transient_data(preprocessed_dir="Preprocessed_Datasets", target_z=2.6):
    """ Loads 6D SPL data: Source (X,Y), Receiver (X,Y,T), and Frequency (Hz) and returns shared norm stats. """
    data_points = {"src_x": [], "src_y": [], "recv_x": [], "recv_y": [], "t": [], "freq": [], "w": []}
    
    csv_files = glob.glob(os.path.join(preprocessed_dir, "*_track.csv"))
    
    # ---------------------------------------------------------
    # IMPORTANT: Update these to where the sound source actually 
    # was located when you recorded this specific dataset.
    # ---------------------------------------------------------
    KNOWN_SOURCE_X = 20.0 
    KNOWN_SOURCE_Y = 0.0
    
    for filepath in csv_files:
        df = pd.read_csv(filepath)
        
        # We no longer filter by target_band. We load ALL bands so the network learns frequency!
        for _, row in df.iterrows():
            # Source Location (Fixed for historical data)
            data_points["src_x"].append(KNOWN_SOURCE_X)
            data_points["src_y"].append(KNOWN_SOURCE_Y)
            
            # Receiver/Sensor Location
            data_points["recv_x"].append(row["X"])
            data_points["recv_y"].append(row["Y"])
            
            # Time & Frequency
            data_points["t"].append(row["segment"] * 60.0)
            data_points["freq"].append(row["band"])
            
            # Convert dB back to linear energy density BEFORE normalizing
            energy_density = 10 ** (row["spl"] / 10.0) / 1e6
            data_points["w"].append(energy_density)

    # Convert to numpy
    arrays = {k: np.array(v, dtype=np.float32) for k, v in data_points.items()}

    # -------------------------------
    # 1. Shared Spatial Normalization
    # Source and Receiver MUST share the same spatial scaling means and stds!
    # -------------------------------
    all_x = np.concatenate([arrays["src_x"], arrays["recv_x"]])
    all_y = np.concatenate([arrays["src_y"], arrays["recv_y"]])
    
    shared_x_mean, shared_x_std = all_x.mean(), all_x.std()
    shared_y_mean, shared_y_std = all_y.mean(), all_y.std()

    # Normalize X
    src_x_norm = (arrays["src_x"] - shared_x_mean) / (shared_x_std + 1e-8)
    recv_x_norm = (arrays["recv_x"] - shared_x_mean) / (shared_x_std + 1e-8)
    
    # Normalize Y
    src_y_norm = (arrays["src_y"] - shared_y_mean) / (shared_y_std + 1e-8)
    recv_y_norm = (arrays["recv_y"] - shared_y_mean) / (shared_y_std + 1e-8)

    # -------------------------------
    # 2. Time, Frequency & Energy Normalization
    # -------------------------------
    t_mean, t_std = arrays["t"].mean(), arrays["t"].std()
    t_norm = (arrays["t"] - t_mean) / (t_std + 1e-8)

    f_mean, f_std = arrays["freq"].mean(), arrays["freq"].std()
    f_norm = (arrays["freq"] - f_mean) / (f_std + 1e-8)

    w_mean, w_std = arrays["w"].mean(), arrays["w"].std()
    w_norm = (arrays["w"] - w_mean) / (w_std + 1e-8)

    return {
        "src_x": src_x_norm.reshape(-1, 1),
        "src_y": src_y_norm.reshape(-1, 1),
        "recv_x": recv_x_norm.reshape(-1, 1),
        "recv_y": recv_y_norm.reshape(-1, 1),
        "t": t_norm.reshape(-1, 1),
        "freq": f_norm.reshape(-1, 1),
        "w": w_norm.reshape(-1, 1),

        # EXACT KEYS expected by your 6D train_acoustic_pinn.py and app.py
        "norm_stats": {
            "src_x_mean": shared_x_mean, "src_x_std": shared_x_std,
            "src_y_mean": shared_y_mean, "src_y_std": shared_y_std,
            "recv_x_mean": shared_x_mean, "recv_x_std": shared_x_std,
            "recv_y_mean": shared_y_mean, "recv_y_std": shared_y_std,
            "t_mean": t_mean, "t_std": t_std,
            "f_mean": f_mean, "f_std": f_std,
            "w_mean": w_mean, "w_std": w_std
        }
    }


def load_boundary_from_stl(stl_path="Twin_006.stl", z_height=2.6, num_samples=2000):
    """ 
    Slices the 3D STL at z_height and extracts 2D boundary points and true face normals. 
    Filters out horizontal surfaces (floors/ceilings).
    """
    mesh = trimesh.load(stl_path)
    
    # 1. Get exact line segments where the mesh faces intersect the Z-plane
    segments, face_indices = trimesh.intersections.mesh_plane(
        mesh, 
        plane_normal=[0, 0, 1], 
        plane_origin=[0, 0, z_height], 
        return_faces=True
    )
        
    if segments is None or len(segments) == 0:
        raise ValueError(f"No mesh intersection found at Z={z_height}. Check model coordinates.")
        
    # Extract X, Y for start (p1) and end (p2) of each segment
    p1 = segments[:, 0, :2]
    p2 = segments[:, 1, :2]
    
    # 2. Calculate lengths to distribute points evenly along the walls
    vecs = p2 - p1
    lengths = np.linalg.norm(vecs, axis=1)
    
    # Filter out near-zero length artifacts
    valid_mask = lengths > 1e-6
    p1, vecs, lengths, face_indices = p1[valid_mask], vecs[valid_mask], lengths[valid_mask], face_indices[valid_mask]
        
    # 3. Get accurate Normal vectors directly from the 3D faces
    mesh_normals = mesh.face_normals[face_indices]
    normals_2d = mesh_normals[:, :2]  # Project 3D normals to 2D
    
    # 4. Remove horizontal surfaces (floors, window sills)
    xy_mag = np.linalg.norm(normals_2d, axis=1)
    wall_mask = xy_mag > 1e-3
    
    p1 = p1[wall_mask]
    vecs = vecs[wall_mask]
    lengths = lengths[wall_mask]
    normals_2d = normals_2d[wall_mask]

    # Re-normalize the valid 2D vectors
    normals_2d = normals_2d / np.linalg.norm(normals_2d, axis=1, keepdims=True)
    
    total_length = np.sum(lengths)
    probs = lengths / total_length
    
    # Randomly select walls based on their physical length
    chosen_indices = np.random.choice(len(p1), size=num_samples, p=probs)
    
    points = []
    normals = []
    
    # 5. Generate the random coordinates strictly along the selected line segments
    for idx in chosen_indices:
        t = np.random.rand() # Random percentage along the segment
        pt = p1[idx] + t * vecs[idx]
        points.append(pt)
        normals.append(normals_2d[idx])
        
    points = np.array(points, dtype=np.float32)
    normals = np.array(normals, dtype=np.float32)

    # 6. Clean corrupted geometry
    valid_pts = np.isfinite(points).all(axis=1) & np.isfinite(normals).all(axis=1)

    return points[valid_pts], normals[valid_pts]