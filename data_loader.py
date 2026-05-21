import pandas as pd
import numpy as np
import os
import glob
import trimesh

def load_transient_data(preprocessed_dir="Preprocessed_Datasets", transforms_file="Datasets/locations_transforms.csv", target_band=1000, target_z=2.6):
    """ Loads SPL data, converts it to linear energy, normalizes, and returns the stats. """
    locs = pd.read_csv(transforms_file).set_index("name")
    data_points = {"x": [], "y": [], "t": [], "w": []}
    
    csv_files = glob.glob(os.path.join(preprocessed_dir, "*_track.csv"))
    
    for filepath in csv_files:
        filename = os.path.basename(filepath)
        loc_name = filename.replace("_track.csv", "")
        loc_name_lookup = "Elevator" if loc_name == "3RD FLOOR LIFT" and "Elevator" in locs.index else loc_name
            
        if loc_name_lookup not in locs.index:
            continue
            
        df = pd.read_csv(filepath)
        df_band = df[df["band"] == target_band]
        
        for _, row in df_band.iterrows():
            data_points["x"].append(row["X"])
            data_points["y"].append(row["Y"])
            data_points["t"].append(row["segment"] * 60.0)
            
            # Convert dB back to linear energy density BEFORE normalizing
            energy_density = 10 ** (row["spl"] / 10.0) / 1e6
            data_points["w"].append(energy_density)

    # Convert to numpy
    x = np.array(data_points["x"], dtype=np.float32)
    y = np.array(data_points["y"], dtype=np.float32)
    t = np.array(data_points["t"], dtype=np.float32)
    w = np.array(data_points["w"], dtype=np.float32)

    # -------------------------------
    # Normalize inputs
    # -------------------------------
    x_mean, x_std = x.mean(), x.std()
    y_mean, y_std = y.mean(), y.std()
    t_mean, t_std = t.mean(), t.std()

    x = (x - x_mean) / (x_std + 1e-8)
    y = (y - y_mean) / (y_std + 1e-8)
    t = (t - t_mean) / (t_std + 1e-8)

    # -------------------------------
    # Normalize output
    # -------------------------------
    w_mean, w_std = w.mean(), w.std()
    w = (w - w_mean) / (w_std + 1e-8)

    return {
        "x": x.reshape(-1, 1),
        "y": y.reshape(-1, 1),
        "t": t.reshape(-1, 1),
        "w": w.reshape(-1, 1),

        # Save normalization stats for the physics math
        "norm_stats": {
            "x_mean": x_mean,
            "x_std": x_std,
            "y_mean": y_mean,
            "y_std": y_std,
            "t_mean": t_mean,
            "t_std": t_std,
            "w_mean": w_mean,
            "w_std": w_std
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