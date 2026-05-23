import glob
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from physicsnemo.models.mlp.fully_connected import FullyConnected

CHECKPOINT = "acoustic_net.pth"

def load_model():
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    net = FullyConnected(in_features=6, out_features=1, num_layers=6, layer_size=256)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    return net, ckpt["stats"]

def predict_spl(net, s, rows):
    def n(a, m, sd): return (a - m) / (sd + 1e-8)
    inp = np.column_stack([
        n(np.full(len(rows), 20.0), s["x_mean"], s["x_std"]),
        n(np.full(len(rows),  0.0), s["y_mean"], s["y_std"]),
        n(rows["X"].values,         s["x_mean"], s["x_std"]),
        n(rows["Y"].values,         s["y_mean"], s["y_std"]),
        n(rows["segment"].values * 60.0, s["t_mean"], s["t_std"]),
        n(rows["band"].values,      s["f_mean"], s["f_std"]),
    ]).astype(np.float32)
    with torch.no_grad():
        w_norm = net(torch.tensor(inp)).numpy().ravel()
    w = w_norm * s["w_std"] + s["w_mean"]
    return 10.0 * np.log10(np.maximum(w, 1e-20) * 1e6)

def metrics(true, pred):
    err = pred - true
    return {
        "MAE (dB)":  np.abs(err).mean(),
        "RMSE (dB)": np.sqrt((err**2).mean()),
        "R²":        r2_score(true, pred),
        "Bias (dB)": err.mean(),
        "p95 (dB)":  np.percentile(np.abs(err), 95),
    }

net, stats = load_model()
dfs = {p.split("/")[-1].replace("_track.csv",""): pd.read_csv(p)
       for p in glob.glob("Preprocessed_Datasets/*_track.csv")}

all_rows = pd.concat(dfs.values())
all_rows["pred_spl"] = predict_spl(net, stats, all_rows)

print("\n── Overall ──────────────────────────────")
for k, v in metrics(all_rows["spl"], all_rows["pred_spl"]).items():
    print(f"  {k:<12} {v:.3f}")

print("\n── Per Room ─────────────────────────────")
for room, df in dfs.items():
    df["pred_spl"] = predict_spl(net, stats, df)
    m = metrics(df["spl"], df["pred_spl"])
    print(f"  {room:<14} MAE={m['MAE (dB)']:.2f}  R²={m['R²']:.3f}  Bias={m['Bias (dB)']:+.2f}")

print("\n── Per Frequency Band ───────────────────")
for band, grp in all_rows.groupby("band"):
    m = metrics(grp["spl"], grp["pred_spl"])
    print(f"  {band:>6} Hz    MAE={m['MAE (dB)']:.2f}  R²={m['R²']:.3f}")