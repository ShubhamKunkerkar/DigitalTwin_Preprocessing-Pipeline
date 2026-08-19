import os
import io
import base64
import logging
import tifffile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from inference import load_model, load_norm_params, predict_heatmap

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Acoustic PINN Backend")

# Enable CORS for the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables to hold the loaded model and data
MODEL = None
NORM = None
SDF = None

@app.on_event("startup")
def startup_event():
    global MODEL, NORM, SDF
    logger.info("Loading model on startup...")
    # Update paths to match the structure in pinn_acoustic folder
    checkpoint_dir = "outputs/pinn_acoustic_solver/outputs/pinn_acoustic"
    sdf_path = "../sdf_slice_z2.25.tif"
    
    try:
        MODEL = load_model(checkpoint_dir, device="cuda")
        NORM = load_norm_params(checkpoint_dir)
        SDF = tifffile.imread(sdf_path).astype(np.float32)
        logger.info("Model and SDF loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")

class PredictionRequest(BaseModel):
    bell_x: float
    bell_y: float
    source_db: float
    min_freq: float
    max_freq: float
    resolution: int = 150

class PredictionResponse(BaseModel):
    image_base64: str

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

def render_heatmap_to_base64(x_grid, y_grid, u_db, sdf, bell_x_px, bell_y_px, freq_hz, source_db, norm, min_spl, max_spl):
    W = norm["W"]
    H = norm["H"]

    fig = Figure(figsize=(10, 5))
    canvas = FigureCanvas(fig)
    ax = fig.add_subplot(111)
    
    # 1. SPL heatmap (bottom layer)
    im = ax.pcolormesh(
        x_grid, y_grid, u_db,
        cmap="jet", shading="auto",
        vmin=min_spl, vmax=max_spl
    )
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.1)
    fig.colorbar(im, cax=cax, label="SPL (dB)")

    # 2. Draw walls on top using contour for crisp vector lines
    ax.contour(sdf, levels=[0], colors='black', linewidths=2.0, extent=[0, W, H, 0], origin='upper')

    # 3. Bell marker
    ax.plot(bell_x_px, bell_y_px, "w*", markersize=20, markeredgecolor="k", markeredgewidth=1.5)
    if isinstance(freq_hz, str):
        title_freq = freq_hz
    else:
        title_freq = f"{freq_hz:.0f} Hz"
    ax.set_title(f"Predicted SPL Heatmap — {title_freq}, S₀={source_db:.1f} dB", fontsize=14)
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", transparent=True)
    buf.seek(0)
    
    b64_string = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{b64_string}"

@app.post("/api/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    if MODEL is None:
        return {"error": "Model not loaded properly"}
        
    logger.info(f"Predicting for freq band [{req.min_freq:.0f} - {req.max_freq:.0f}] Hz, bell=({req.bell_x:.1f}, {req.bell_y:.1f}), S0={req.source_db:.1f} dB")
    
    FREQ_BANDS_HZ = np.array([
        100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
        1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000,
        6300, 8000, 10000, 12500, 16000,
    ])
    
    target_bands = FREQ_BANDS_HZ[(FREQ_BANDS_HZ >= req.min_freq) & (FREQ_BANDS_HZ <= req.max_freq)]
    if len(target_bands) == 0:
        target_bands = [req.min_freq]

    total_energy = 0.0
    x_grid, y_grid = None, None

    for f in target_bands:
        xg, yg, u_db, _ = predict_heatmap(
            model=MODEL,
            bell_x_px=req.bell_x,
            bell_y_px=req.bell_y,
            source_db=req.source_db,
            freq_hz=f,
            norm=NORM,
            sdf_image=SDF,
            resolution=req.resolution,
            device="cuda",
        )
        x_grid, y_grid = xg, yg
        total_energy += 10**(u_db / 10.0)

    combined_u_db = 10.0 * np.log10(total_energy + 1e-12)

    # Use fixed visualization range 40-120 dB since sliders were removed
    b64_img = render_heatmap_to_base64(
        x_grid, y_grid, combined_u_db, SDF,
        req.bell_x, req.bell_y, f"Band [{req.min_freq:.0f}-{req.max_freq:.0f} Hz]", req.source_db, NORM,
        40.0, 120.0
    )
    
    return PredictionResponse(image_base64=b64_img)

# Serve the frontend statically
frontend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))

@app.get("/")
async def serve_index():
    return FileResponse(os.path.join(frontend_path, "index.html"))

app.mount("/", StaticFiles(directory=frontend_path), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend:app", host="0.0.0.0", port=8000, reload=True)
