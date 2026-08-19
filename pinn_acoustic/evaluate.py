import os
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import logging

import physicsnemo.sym
from physicsnemo.sym.hydra import to_absolute_path

from inference import load_model, load_norm_params
from pinn_acoustic_solver import load_and_unpivot_data, load_sdf, sample_sdf_at_points

import hydra
from omegaconf import DictConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@physicsnemo.sym.main(config_path="conf", config_name="config")
def evaluate(cfg: DictConfig):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    # 1. Load ground truth data using the existing loader
    logger.info("Loading evaluation data (all sensor readings)...")
    data, norm = load_and_unpivot_data(cfg)
    sdf = load_sdf(cfg)
    
    n_samples = data["x"].shape[0]
    logger.info(f"Loaded {n_samples} ground truth data points.")
    
    # 2. Load trained model
    checkpoint_dir = to_absolute_path("outputs/pinn_acoustic_solver/outputs/pinn_acoustic")
    try:
        model = load_model(checkpoint_dir, device=device)
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load model from {checkpoint_dir}. Did you train it?")
        return
        
    # 3. Prepare batched inputs for inference
    batch_size = 8192
    
    # Sample SDF for data points
    sdf_vals = sample_sdf_at_points(sdf, data["x"].ravel(), data["y"].ravel(), norm["W"], norm["H"])

    # Send inputs to device
    invar = {
        "x": torch.tensor(data["x"], device=device),
        "y": torch.tensor(data["y"], device=device),
        "x_s": torch.tensor(data["x_s"], device=device),
        "y_s": torch.tensor(data["y_s"], device=device),
        "S0": torch.tensor(data["S0"], device=device),
        "f": torch.tensor(data["f"], device=device),
        "sdf": torch.tensor(sdf_vals.reshape(-1, 1), device=device),
    }
    
    u_pred_list = []
    
    # Run inference in batches
    logger.info("Running inference through PINN model...")
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        batch = {k: v[start:end] for k, v in invar.items()}
        with torch.no_grad():
            out = model(batch)
        u_pred_list.append(out["u"].cpu().numpy())
        
    u_pred_norm = np.concatenate(u_pred_list).reshape(-1, 1)
    
    # 4. Compute SPL and format targets
    u_true_norm = data["u"]
    
    # De-normalize ground truth to Decibels (dB)
    u_true_db = u_true_norm * norm["u_range"] + norm["u_min"]
    u_pred_db = u_pred_norm * norm["u_range"] + norm["u_min"]
    
    # 5. Compute regression metrics
    from sklearn.metrics import mean_absolute_percentage_error
    
    mse = mean_squared_error(u_true_db, u_pred_db)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(u_true_db, u_pred_db)
    r2 = r2_score(u_true_db, u_pred_db)
    
    # Normalized MAE (NMAE) as a percentage of the data range
    db_range = u_true_db.max() - u_true_db.min()
    if db_range > 0:
        nmae_percent = (mae / db_range) * 100.0
    else:
        nmae_percent = 0.0
    
    logger.info("\n" + "="*50)
    logger.info("EVALUATION METRICS (Regression on Sensor Data)")
    logger.info("="*50)
    logger.info(f"Mean Squared Error (MSE):     {mse:.2f} dB^2")
    logger.info(f"Root Mean Squared Err (RMSE): {rmse:.2f} dB")
    logger.info(f"Mean Absolute Error (MAE):    {mae:.2f} dB")
    logger.info(f"Normalized MAE (Error %):     {nmae_percent:.2f} %")
    logger.info(f"R-squared (R2) Score:         {r2:.4f}")
    logger.info("="*50 + "\n")
    
    # Save detailed CSV
    output_csv = "evaluation_results.csv"
    df = pd.DataFrame({
        "u_true_db": u_true_db.ravel(),
        "u_pred_db": u_pred_db.ravel(),
        "error_db": np.abs(u_true_db - u_pred_db).ravel()
    })
    df.to_csv(output_csv, index=False)
    logger.info(f"Detailed predictions saved to {output_csv}")

if __name__ == "__main__":
    evaluate()
