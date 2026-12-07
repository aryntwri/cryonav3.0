# CryoNav 3.0

Iceberg detection and safe-route planning for polar shipping, built on Sentinel-1 radar (SAR) imagery.

A U-Net segments icebergs in SAR tiles, an LSTM estimates how they will drift, and an A* pathfinder plots the safest route between a vessel and a waypoint. Everything runs in an interactive Streamlit dashboard.

Built by **Team CodeCrew** for the Smart India Hackathon (SIH) 2026 internal round at Bennett University (problem statement 26059), in a 24-hour window. This is a hackathon prototype, not a navigation tool.

![CryoNav dashboard](assets/demo.png)

## What it does

- **Detects icebergs** in Sentinel-1 SAR tiles with a small U-Net (PyTorch).
- **Predicts drift** with an LSTM that maps wind and current history to a displacement vector.
- **Plans a route** with 8-connected A* on a 21 x 35 hazard grid, from the vessel to the waypoint.
- **Adjustable safety buffer:** widen the clearance around every iceberg (0 to 3 grid cells).
- **Adjustable drift velocity:** change how fast icebergs move in simulation mode.
- **Hazard intensity:** Clear Sea, Moderate or Dense Pack.

The dashboard re-plans every 1.5 seconds and can be paused.

## Two modes

| Mode | Hazards come from | Drift comes from |
|---|---|---|
| **Simulation (synthetic)**, default | Randomly generated iceberg clusters | Drift Velocity slider |
| **Live Satellite (CNN + LSTM)** | U-Net run on the bundled real SAR tiles (`sar_tile_*.npy`) | LSTM, fed a simulated wind/current stream |

The ten bundled live-mode tiles are the ones with the most iceberg coverage in the dataset, and they come from the dataset the U-Net was trained on. Icebergs fill a large part of each tile, so at the default safety buffer of 1 the planner often reports "Route Blocked". Set the buffer to 0 to see routes on most tiles.

## Quick start

Developed and tested on Python 3.14.4. Other versions are untested. No GPU is needed.

```bash
git clone https://github.com/aryntwri/cryonav3.0
cd cryonav3.0
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run cryonav.py
```

Open the local URL that Streamlit prints. The trained weights (`unet_iceberg.pt`, `lstm_drift.pt`, `lstm_norm.npz`) and ten sample SAR tiles are included, so the app runs without downloading anything. Run all commands from the repo folder.

## How it works

1. **Perception:** the U-Net (`TinyUNet`, 1 -> 16 -> 32 -> 64 channels, two pooling levels) turns a SAR tile into an iceberg mask. The mask is downsampled to the 21 x 35 hazard grid.
2. **Prediction:** the LSTM (`DriftLSTM`, 4 input features, 24-step window) outputs a (dx, dy) drift that shifts the hazard grid.
3. **Safety buffer:** the grid is dilated by the chosen radius, with a clear zone around the vessel.
4. **Planning:** A* finds the shortest path that avoids the dilated hazards and does not cut corners between blocked cells.
5. **Display:** the dashboard draws icebergs, buffer zones and the route, plus telemetry.

## Dataset

The U-Net is trained on the [Sentinel-1 oceanic and atmospheric phenomena dataset](https://zenodo.org/records/14279466) by Quankun Li, Xue Bai and Xupu Geng (Xiamen University), DOI [10.5281/zenodo.14279466](https://doi.org/10.5281/zenodo.14279466), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

It contains 5,011 manually annotated 256 x 256 SAR slices at 100 m resolution covering 12 ocean and atmosphere phenomena, icebergs among them. The dataset is **not** included in this repo.

**Changes made for this project:** tiles are min-max normalised and resized to 64 x 64, annotations are reduced to a binary iceberg / not-iceberg mask, and each tile is augmented with horizontal, vertical and combined flips (4x).

## Training it yourself (optional)

Download the dataset from Zenodo and arrange it as:

```
zenodo_data/
  images/   *.tiff   (SAR tiles)
  labels/   *.png    (colour-coded annotations)
```

Then, from the repo folder:

```bash
python cnn_iceberg_segmentation.py   # trains the U-Net  -> unet_iceberg.pt, outputs/cnn_*.png
python lstm_drift_predictor.py       # trains the LSTM   -> lstm_drift.pt, lstm_norm.npz, outputs/lstm_*.png
python make_sar_tiles.py             # regenerates the sample tiles (sar_tile_0..9.npy)
```

## Project structure

| File | Purpose |
|---|---|
| `cryonav.py` | Streamlit dashboard: hazard field, safety buffer, A* planner, rendering |
| `cryonav_models.py` | Model definitions and inference helpers used by the app |
| `build_dataset.py` | Loads and pairs the Zenodo tiles with their labels, makes the train/test split |
| `cnn_iceberg_segmentation.py` | U-Net training script |
| `lstm_drift_predictor.py` | LSTM training script (simulated wind/current data) |
| `make_sar_tiles.py`, `pick_clean_icebergs.py`, `clean_iceberg_stems.txt` | Pick and export demo tiles |
| `unet_iceberg.pt`, `lstm_drift.pt`, `lstm_norm.npz` | Trained weights and normalisation stats |
| `sar_tile_*.npy` | Sample SAR tiles for live mode |
| `outputs/` | Training curves and sample predictions |

## Results

The U-Net training script reports a mean per-tile Dice of roughly 0.85 on its held-out split (see `outputs/cnn_training_curve.png`). **Treat that number with caution:** most tiles in the dataset contain no icebergs, and an empty prediction on an empty tile scores a perfect 1.0. It is not a measure of how well icebergs are found.

The LSTM reaches a test MSE of about 0.027 on its simulated drift data (see `outputs/lstm_training_curve.png` and `outputs/lstm_drift_path.png`). That only shows it learned the simulator's rule, not that it predicts real iceberg drift.

## Limitations

- **The LSTM is trained on simulated data.** It learns a made-up wind/current -> drift rule, and in live mode it is fed a synthetic random-walk input, not real weather or ocean-current data. It has not been validated against real iceberg drift.
- **Drift Velocity slider:** it drives simulation mode only. In live mode the LSTM sets the drift.
- **U-Net quality is unproven.** It is a very small model trained at 64 x 64, run at 256 x 256 in the app. The 4x flip augmentation was applied before the train/test split, so flipped copies of the same tile appear on both sides, which makes the test score optimistic.
- **Telemetry is illustrative.** The "AI Trajectory Confidence" value is a heuristic computed from the slider settings, and path length uses an assumed 2.4 NM per grid cell.
- **Fixed scenario:** the vessel and waypoint positions and the grid size are hard-coded.
- **Not for real navigation.** Do not use this for actual route planning.

## Background

This was my first full Python project. Most of the code was written with help from free AI models (Anthropic and DeepSeek). 

## Credits and licence
Sentinel-1 data: Copernicus / ESA. Annotated dataset: Li, Bai & Geng (CC BY 4.0).
