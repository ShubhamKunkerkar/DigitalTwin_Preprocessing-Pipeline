# Acoustic Digital Twin

A digital copy of one floor of a campus building that estimates how loud a sound is at any point in the air around its walls.

You choose where the sound comes from, its frequency and its loudness. A trained neural network then predicts the sound level across a slice of the building and shows it as a colour map in the browser.

The network is **physics-informed**: it learns from real sound measurements and is also trained to follow an equation for how sound energy spreads and is absorbed.

## How it works

```mermaid
flowchart LR
    A[Phone recordings<br/>GeoJSON] --> B[preprocess.py]
    P[Room positions<br/>from the 3D model] --> B
    B --> C[CSV files<br/>sound level per frequency band]
    C --> D[train.py]
    S[Building model<br/>Twin_006.stl] --> D
    D --> M[acoustic_net_3d.pth]
    M --> W[app.py<br/>web viewer]
    S --> W
    C --> W
```

1. **Measure.** Sound was recorded at 9 locations on the floor with a phone app, one reading per second, split into 23 frequency bands (100 Hz to 16 kHz).
2. **Preprocess.** Readings are averaged per minute and matched with the position of each room in the 3D model.
3. **Train.** The network learns from the measurements and the physics equation together.
4. **View.** A Flask server runs the trained network and a web page draws the result.

## The physics

The model solves a steady-state diffusion-absorption equation for acoustic energy `w`. It has the same form as heat conduction with losses:

$$-D\,\nabla^2 w + \alpha(f)\,w = \text{source}$$

| Term | Meaning | Value in the code |
|---|---|---|
| `D` | How quickly sound energy spreads | 10.0 |
| `α(f)` | Absorption, which rises with frequency | `C·M + 4·m_air·C`, with `m_air = 0.00046·(f in kHz)²` |
| `C` | Speed of sound | 343 m/s |
| `M` | Base room absorption | 0.01 |
| `source` | Sound source, as a smooth Gaussian bump | amplitude 100, spread 0.5 m |

**Boundary condition.** `w = 0` on the building surfaces and on the outer box. This is built into the network output instead of being learned:

$$w = \text{NN}(x) \cdot \tanh(\text{SDF})$$

The SDF is the distance to the nearest surface, calculated from the STL model, so the output is always zero at a wall.

**Training loss.** `physics error + λ × measurement error`

- **Physics error:** how far the prediction is from satisfying the equation, checked at 4,096 points per step out of a pool of 50,000 points in the air.
- **Measurement error:** the difference from the measured energy. Averages made from more readings count more.
- **λ** rises from 0 to 0.5 over the first 500 epochs, so the network learns the general physics first.

## The network

| | |
|---|---|
| Inputs (7) | Listener X, Y, Z; source X, Y, Z; frequency (log scale, 0 to 1) |
| Output (1) | Acoustic energy, converted to sound level in dB |
| Size | 6 hidden layers of 256 units, about 331,000 parameters |
| Training | Adam, learning rate 1e-4, 5,000 epochs |
| Frequency range | 63 Hz to 8 kHz (measurements start at 100 Hz) |
| Libraries | PyTorch and NVIDIA PhysicsNeMo |

## The data

| | |
|---|---|
| Recorded locations | 9: B304, B309, B311, B315, B317, HOD cabin, washroom, water cooler, 3rd floor lift |
| Used for training | 8 (the lift recording is not preprocessed) |
| Rows | 5,704 in total, 4,960 within the trained frequency range |
| Measured levels | 28.9 to 89.2 dB within that range |
| Building model | `Twin_006.stl`, 11,912 triangles, about 110 × 48 × 5.5 m |

Each row in `Preprocessed_Datasets/*_track.csv` is one frequency band for one minute:

| Column | Meaning |
|---|---|
| `segment` | Minute number within the recording |
| `num_readings` | How many readings were averaged |
| `X`, `Y` | Room position in the 3D model (m) |
| `t_seconds` | Time since the first segment |
| `band` | Centre frequency of the 1/3-octave band (Hz) |
| `spl` | Average sound level (dB) |

## Project structure

```
├── Datasets/                  Raw recordings and room positions
├── Preprocessed_Datasets/     Cleaned CSV files used for training
├── New_Hope/
│   ├── preprocess.py          Raw recordings to CSV files
│   ├── data_loader.py         Loads CSVs, distances to walls and weights
│   ├── train.py               Trains the physics-informed network
│   ├── app.py                 Flask server that runs the trained network
│   ├── index.html             Web viewer
│   └── eval.py                Older evaluation script (see Limitations)
├── Twin_006.stl               3D model of the building floor
└── acoustic_net_3d.pth        Trained network
```

## Getting started

The project was developed with Python 3.12. A GPU is used if one is available; otherwise it runs on the CPU, where training is much slower.

```bash
git clone https://github.com/ShubhamKunkerkar/DigitalTwin_Preprocessing-Pipeline.git
cd DigitalTwin_Preprocessing-Pipeline
pip install torch nvidia-physicsnemo trimesh rtree scipy numpy pandas flask
```

`requirements_viz.txt` belongs to an earlier viewer and is not needed.

Run every command from the **main project folder**, because the scripts look for the data and the model there.

### View the results

The trained network is included, so you can start here:

```bash
python New_Hope/app.py
```

Open <http://localhost:5005>. To use another port, set the `PORT` environment variable. The server accepts connections from other devices on your network, so run it only on a network you trust.

### Train it again

```bash
python New_Hope/preprocess.py   # optional, the CSV files are included
python New_Hope/train.py        # replaces acoustic_net_3d.pth
```

## Using the server directly

`GET /api/info` returns the building size, frequency bands and default values.

`POST /api/slice` returns the sound level on one slice:

```bash
curl -X POST http://localhost:5005/api/slice \
  -H "Content-Type: application/json" \
  -d '{"src_x": 0, "src_y": 0, "src_z": 1.2, "frequency": 1000, "source_spl": 80, "axis": "z", "pos": 1.2, "resolution": 70}'
```

| Field | Meaning |
|---|---|
| `src_x`, `src_y`, `src_z` | Source position (m) |
| `frequency` | In Hz, moved to the nearest measured band |
| `source_spl` | Sound level at the source (dB) |
| `axis`, `pos` | Slice direction (`x`, `y` or `z`) and its position (m) |
| `resolution` | Points per side, 20 to 120 |

Points inside solid parts of the building are returned as `null`.

## Limitations

- **Accuracy has not been measured for the current network.** `eval.py` was written for an earlier version with 4 inputs and a different model file, so it does not work with `acoustic_net_3d.pth`.
- **One position per room.** Each recording is placed at a single point, so the data says little about how sound varies within a room.
- **The real sources are unknown.** The recordings are of everyday background noise, so training places their source at the centre of the building.
- **Simple walls.** Every surface uses the same `w = 0` condition. Different materials and reflections are not modelled.
- **Listener height is assumed** to be 1.2 m for all measurements.

## Next steps

- Update `eval.py` for the current network and test it on a room left out of training.
- Add the lift recording to the training data.
- Record at several points in each room, with a known sound source.

## Credits

Developed by [Shubham Kunkerkar](https://github.com/ShubhamKunkerkar) with Prof. Sumit Sen, IIT Bombay.

Thesilentprogramer wrote the first version of the training code and moved it to PhysicsNeMo. Shubham Indulkar merged the early pull requests.
