# Acoustic Digital Twin

A digital copy of one floor of a campus building that estimates how loud the college bell, and everyday sound, is at any point on the floor.

Move the bell on the page, set its loudness and choose a frequency range. A trained neural network draws a colour map of the sound level over the floor plan.

The network is **physics-informed**: it learns from real sound recordings and is also given an equation for how sound spreads and is absorbed.

> **Status: work in progress.** The network fits the recordings reasonably well, but the bell physics is not correct yet. Please read [Known limits](#known-limits) before using the results.

## How it works

```mermaid
flowchart LR
    A[Phone recordings<br/>GeoJSON] --> B[CSV files]
    P[Walking paths and<br/>room positions] --> C[Recordings<br/>with positions]
    B --> C
    S[Building model<br/>Twin_009.stl] --> D[Wall distance map<br/>25 pixels per metre]
    C --> E[Positions in<br/>map pixels]
    D --> E
    E --> T[Training]
    D --> T
    R[Bell recordings<br/>Bell_Info] --> T
    T --> M[Trained network]
    M --> W[Web viewer]
    D --> W
```

1. **Record.** Phones recorded the sound level once per second in 23 frequency bands, from 100 Hz to 16 kHz.
2. **Add positions.** Three phones stayed in one place and three were carried along walking routes. Each reading is given a position in the building model.
3. **Map the walls.** The 3D model is cut at a height of 2.25 m. Each pixel of the map stores the distance to the nearest wall, and is negative inside a wall.
4. **Train.** The network learns from the recordings, the bell and the equation together.
5. **View.** A FastAPI server runs the network and the web page shows the result.

## The data

All recordings were made on 17 July 2026.

| Recording | Type | Readings |
|---|---|---|
| Library | One position | 1,921 |
| B317 | One position | 1,821 |
| HOD room, next to the bell | One position | 917 |
| Route 1 | Walking | 940 |
| Route 2 | Walking | 836 |
| Route 3 | Walking | 809 |
| **Total** | | **7,244** |

With 23 frequency bands per reading, this gives 166,512 training values.

### The bell

`Bell_Info` holds three bell rings, recorded in the HOD room, where the usual level is about 63 dB:

| Ring | Time (IST) | Length | Peak level |
|---|---|---|---|
| 1 | 12:50:00 | about 3 s | 103.5 dB |
| 2 | 12:55:00 | about 3 s | 100.7 dB |
| 3 | 13:00:05 | about 2 s | 102.5 dB |

Training uses the loudness of ring 1 at its peak, in each frequency band, as the strength of the bell.

## The model

| | |
|---|---|
| Inputs (7) | Listener X and Y, bell X and Y, bell loudness, frequency, distance to the nearest wall |
| Outputs (2) | Sound level, and absorption `α` |
| Type | Fourier network, 6 layers of 256 units, about 369,000 parameters |
| Training | Adam, learning rate 1e-3, 3,000 steps |
| Libraries | PyTorch, NVIDIA PhysicsNeMo and PhysicsNeMo Sym |

The equation used in open space is:

$$\nabla^2 u - \alpha\,u = 0$$

where `u` is the sound level, scaled to between 0 and 1.

Training combines four goals:

| Goal | Weight |
|---|---|
| Match the recordings | 10 |
| Follow the equation in open space | 1 |
| Lowest level inside walls | 5 |
| Match the bell's loudness at the bell's position | 50 |

## Results

Measured on the same recordings the network was trained on:

| | Average error | R² |
|---|---|---|
| **This network** | **3.8 dB** | **0.82** |
| Always guessing the average for each frequency | 9.5 dB | 0.29 |

This shows how well the network fits its training data. It does **not** show how accurate it is in new places, which has not been tested yet.

The error differs between recordings, from 1.6 dB in the library to 6.3 dB on Route 3.

## Known limits

**The physics**
- **The equation has little effect.** The network also chooses the absorption `α`, with no limits, so it can make the equation balance for almost any answer.
- **The equation has no sound source.** The bell is added as a separate training goal instead.
- **The bell's loudness is scaled incorrectly.** The bell and the recordings use different scales. At 1,000 Hz the bell measured 71 dB, but training aims for about 26 dB at its position.
- **The equation uses decibels.** It should use sound energy, which is what spreads and adds up.
- **Wall reflections and distance decay are not included**, although comments in the solver mention them.

**The data**
- **Background noise is labelled as bell sound.** Every reading is used as if the bell were ringing at full loudness, but it was ringing in only 49 of the 7,244 readings. The ring times in `bell_ring_events.csv` are not used yet.
- **The bell is clear in only one recording.** Away from the HOD room it is hard to separate from background noise, so there is little data on how its sound travels.
- **The bell was recorded in one position only.** Results after moving it in the viewer are not backed by measurements.

**The viewer**
- **It works for this building only.** A new STL file needs a new wall map, new recordings and new training.
- **It needs an NVIDIA GPU**, because `cuda` is set in `backend.py`.
- **One loudness is used for every frequency**, and values above about 104.5 dB make no difference.

## Project structure

```
├── New_Datasets/              Raw recordings and fixed positions
├── CSV_Files_New/             Recordings as CSV files
├── Paths/                     Positions along the walking routes
├── Output/                    Recordings with positions, and the merged files
├── Bell_Info/                 Bell rings, loudness per frequency and position
├── New_Hope/                  Data preparation scripts
├── pinn_acoustic/
│   ├── pinn_acoustic_solver.py    Training
│   ├── evaluate.py                Error on the recordings
│   ├── inference.py               Sound maps from the command line
│   ├── backend.py                 Web server
│   ├── conf/config.yaml           Settings
│   └── outputs/                   Trained networks and results
├── frontend/                  Web page
├── Twin_009.stl               3D model of the floor
├── sdf_slice_z2.25.tif        Wall distance map
└── Datasets/, Preprocessed_Datasets/   Data from the earlier version
```

## Getting started

You need Python 3.12 or newer, and an NVIDIA GPU for the viewer.

```bash
git clone https://github.com/ShubhamKunkerkar/DigitalTwin_Preprocessing-Pipeline.git
cd DigitalTwin_Preprocessing-Pipeline
pip install torch nvidia-physicsnemo nvidia-physicsnemo-sym hydra-core numpy pandas scikit-learn matplotlib tifffile fastapi uvicorn
```

Exact package versions were not recorded, so you may need to adjust them.

Run the commands below from the `pinn_acoustic` folder:

```bash
cd pinn_acoustic
```

### View the results

A trained network is included.

```bash
python backend.py
```

Open <http://localhost:8000>. The server accepts connections from other devices on your network, so run it only on a network you trust.

### Make a sound map without the web page

This also works without a GPU if you add `--device cpu`:

```bash
python inference.py --bell_x 1211.57 --bell_y 630.20 --source_db 71 --freq 1000 \
  --checkpoint_dir outputs/pinn_acoustic_solver/outputs/pinn_acoustic
```

Positions are in map pixels: X from 0 to 3014 and Y from 0 to 1451. The map and a CSV file are saved in `inference_results`.

### Train and evaluate

```bash
python pinn_acoustic_solver.py
python evaluate.py
```

Training saves into `outputs/pinn_acoustic_solver`, where the included network is. Move that folder somewhere else first if you want to keep it and start from zero.

### Prepare new recordings

Run these from the **main project folder**, in this order. They also need `pip install trimesh mesh-to-sdf pillow`.

| Step | Script | What it does |
|---|---|---|
| 1 | `New_Hope/GeoToCSV.py` | Converts recordings to CSV |
| 2 | `New_Hope/Static_Location_Mapping.py` | Adds positions to the fixed recordings |
| 3 | `New_Hope/AppendXY.py` | Adds positions to the walking routes |
| 4 | `New_Hope/Mergeing.py` | Merges everything into one file |
| 5 | `New_Hope/sdf_slice.py` | Makes the wall distance map |
| 6 | `New_Hope/BlenderSpace_to_Image.py` | Converts positions to map pixels |

## Next steps

1. Rewrite the equation in sound energy, with the bell as its source and realistic limits on absorption.
2. Use the ring times to separate the bell from background noise.
3. Test on a route the network has not seen.
4. Record a steady, known sound at 10 to 15 places, from near to far.
5. Solve the equation directly for any uploaded STL file, and compare it with the network.

## Earlier version

The first 3D version, trained on recordings from 8 rooms, is in the [`New_WithProperData`](https://github.com/ShubhamKunkerkar/DigitalTwin_Preprocessing-Pipeline/tree/New_WithProperData) branch.
