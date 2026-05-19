import pandas as pd
import numpy as np
import os

def load_transient_data(preprocessed_dir="Preprocessed_Datasets", transforms_file="Datasets/locations_transforms.csv", target_band=1000):
    """
    Loads preprocessed SPL data, extracts time 't' from the 'segment' column,
    and returns point cloud data (x, y, z, t, w) for Modulus PointwiseConstraint.
    """
    # Load Z coordinates from transforms file
    locs = pd.read_csv(transforms_file)
    locs = locs.set_index("name")
    
    data_points = {"x": [], "y": [], "z": [], "t": [], "w": []}
    
    for filename in os.listdir(preprocessed_dir):
        if not filename.endswith("_track.csv"):
            continue
            
        loc_name = filename.replace("_track.csv", "")
        # Find corresponding Z coordinate. If Elevator vs 3RD FLOOR LIFT, handle manually.
        if loc_name == "3RD FLOOR LIFT" and "Elevator" in locs.index:
            loc_name_lookup = "Elevator"
        else:
            loc_name_lookup = loc_name
            
        if loc_name_lookup not in locs.index:
            continue
            
        z_val = locs.loc[loc_name_lookup, "pos_z"]
        
        # Read the CSV
        filepath = os.path.join(preprocessed_dir, filename)
        df = pd.read_csv(filepath)
        
        # Filter by target frequency band
        df_band = df[df["band"] == target_band]
        if len(df_band) == 0:
            continue
            
        # Iterate over each time segment
        for _, row in df_band.iterrows():
            x_val = row["X"]
            y_val = row["Y"]
            t_val = row["segment"] * 60.0  # Convert 1-minute segments to seconds
            spl_val = row["spl"]
            
            # Convert SPL to proportional energy density w
            # w is proportional to 10^(spl / 10)
            # We scale it down to avoid exploding gradients during training
            w_val = 10 ** (spl_val / 10.0) / 1e6 
            
            data_points["x"].append([x_val])
            data_points["y"].append([y_val])
            data_points["z"].append([z_val])
            data_points["t"].append([t_val])
            data_points["w"].append([w_val])
        
    # Convert to numpy arrays format required by Modulus
    invar = {
        "x": np.array(data_points["x"], dtype=np.float32),
        "y": np.array(data_points["y"], dtype=np.float32),
        "z": np.array(data_points["z"], dtype=np.float32),
        "t": np.array(data_points["t"], dtype=np.float32)
    }
    outvar = {
        "w": np.array(data_points["w"], dtype=np.float32)
    }
    
    return invar, outvar
