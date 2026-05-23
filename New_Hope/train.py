import warnings
# Suppress all PyTorch and Warp Deprecation/User warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import os
import torch
from physicsnemo.models.mlp.fully_connected import FullyConnected
import trimesh
import numpy as np

# --- Physics Constants ---
D = 10.0    
C = 343.0   
M = 0.01    

# --- Synthetic Source Spread ---
SOURCE_AMP = 100.0
SIGMA = 0.5

def generate_sdf_pool(stl_path="Twin_006.stl", target_pool=50000):
    """
    Loads the 3D mesh, generates points exclusively INSIDE the room, 
    and calculates the exact distance to the nearest wall (SDF) in batches to save RAM.
    """
    if not os.path.exists(stl_path):
        raise FileNotFoundError(f"Cannot find STL file at: {stl_path}")
    
    print("Loading 3D Mesh for SDF processing...")
    mesh = trimesh.load(stl_path, force='mesh')
    
    bounds_min, bounds_max = mesh.bounds
    print(f"Room Bounding Box: {bounds_min} to {bounds_max}")
    
    # 1. Generate points in smaller batches to prevent OOM (Out of Memory) kills
    print("Filtering exterior points in batches...")
    valid_points = []
    batch_size = 5000  # Smaller generation chunks
    
    while len(valid_points) < target_pool:
        raw_points = np.random.uniform(bounds_min, bounds_max, (batch_size, 3))
        inside_mask = mesh.contains(raw_points)
        valid_points.extend(raw_points[inside_mask])
        print(f"  -> Found {len(valid_points)} valid interior points so far...")
        
    interior_points = np.array(valid_points)[:target_pool]
    
    # 2. Calculate SDF (Distance to nearest wall) in chunks
    print("Calculating exact SDF distances to walls in batches...")
    distances = []
    chunk_size = 1000 # Process 10k points at a time
    
    for i in range(0, len(interior_points), chunk_size):
        chunk = interior_points[i:i+chunk_size]
        _, dists, _ = trimesh.proximity.closest_point(mesh, chunk)
        distances.extend(dists)
        print(f"  -> Processed SDF for {min(i+chunk_size, target_pool)} / {target_pool} points...")
    
    return interior_points, np.array(distances), bounds_min, bounds_max

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Starting 3D Parametric SDF PINN on {device}...\n" + "-"*40)
    
    # 1. Generate the Static Data Pool
    pts, sdf, b_min, b_max = generate_sdf_pool()
    
    pts_tensor = torch.tensor(pts, dtype=torch.float32, device=device)
    sdf_tensor = torch.tensor(sdf, dtype=torch.float32, device=device).unsqueeze(1)
    
    # 6 Inputs: (X, Y, Z, SourceX, SourceY, SourceZ)
    net = FullyConnected(in_features=6, out_features=1, num_layers=6, layer_size=256).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)

    BATCH_SIZE = 4096
    
    print("\nBeginning 3D Training Loop...")
    for epoch in range(5000):
        optimizer.zero_grad()

        # 2. Sample a random batch of interior coordinates & their SDFs
        idx = torch.randperm(len(pts_tensor), device=device)[:BATCH_SIZE]
        coords = pts_tensor[idx].requires_grad_(True)
        sdf_batch = sdf_tensor[idx]

        rxc, ryc, rzc = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3]

        # 3. Randomize the parametric source location (within bounds)
        src_idx = torch.randint(0, len(pts_tensor), (BATCH_SIZE,), device=device)
        sxc = pts_tensor[src_idx, 0:1]
        syc = pts_tensor[src_idx, 1:2]
        szc = pts_tensor[src_idx, 2:3]

        # 4. The Exact Ansatz Formulation (w_real = NN * tanh(SDF))
        # This mathematically forces the energy to 0 at the walls.
        nn_out = net(torch.cat([rxc, ryc, rzc, sxc, syc, szc], dim=-1))
        w_real = nn_out * torch.tanh(sdf_batch)

        # 5. Calculate 3D Spatial Gradients
        w_x = torch.autograd.grad(w_real, rxc, grad_outputs=torch.ones_like(w_real), create_graph=True)[0]
        w_y = torch.autograd.grad(w_real, ryc, grad_outputs=torch.ones_like(w_real), create_graph=True)[0]
        w_z = torch.autograd.grad(w_real, rzc, grad_outputs=torch.ones_like(w_real), create_graph=True)[0]
        
        w_xx = torch.autograd.grad(w_x, rxc, grad_outputs=torch.ones_like(w_x), create_graph=True)[0]
        w_yy = torch.autograd.grad(w_y, ryc, grad_outputs=torch.ones_like(w_y), create_graph=True)[0]
        w_zz = torch.autograd.grad(w_z, rzc, grad_outputs=torch.ones_like(w_z), create_graph=True)[0]

        # 6. The 3D Gaussian Source Term
        source_term = SOURCE_AMP * torch.exp(
            -((rxc - sxc)**2 + (ryc - syc)**2 + (rzc - szc)**2) / (2 * SIGMA**2)
        )

        # 7. 3D Steady-State Diffusion Equation
        pde_res = -D * (w_xx + w_yy + w_zz) + (C * M) * w_real - source_term
        
        # Notice there is no boundary loss! The Ansatz handles it perfectly.
        loss = torch.mean(pde_res ** 2)
        
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0:
            print(f"Epoch {epoch:4d} | PDE Loss: {loss.item():.4e}")

    # Save bounds along with model so the Streamlit sliders know the room limits
    torch.save({
        "model_state_dict": net.state_dict(),
        "bounds_min": b_min.tolist(),
        "bounds_max": b_max.tolist()
    }, "acoustic_net_3d.pth")
    print("\nTraining complete! 3D Model and bounds saved to acoustic_net_3d.pth")

if __name__ == "__main__":
    main()