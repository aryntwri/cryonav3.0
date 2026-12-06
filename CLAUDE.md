# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

CryoNav 3.0 is a Streamlit demo (Team CodeCrew, SIH problem statement 26059) for polar ship navigation. A U-Net segments icebergs from Sentinel-1 SAR tiles, an LSTM predicts iceberg drift, and A* plans a route around the hazards. `../cryonav1.0` and `../cryonav2.0` are earlier snapshots. Work in this folder unless told otherwise.

## Environment

Use the venv at `/home/aryan/python/.venv` (Python 3.14). It has torch, opencv, streamlit, matplotlib and pytest. The `../venv` venv is missing torch and cv2, so it cannot run this code. There is no requirements file, git repo or test suite here.

Run every script **from this directory**. Paths such as `zenodo_data/`, `*.pt`, `*.npz`, `sar_tile_*.npy` and `outputs/` are relative to the current working directory.

## Commands

```bash
PY=/home/aryan/python/.venv/bin/python

$PY build_dataset.py              # self-test: load and pair zenodo_data, print shapes and iceberg fraction
$PY cnn_iceberg_segmentation.py   # train TinyUNet on real Zenodo data -> unet_iceberg.pt, outputs/cnn_*.png
$PY lstm_drift_predictor.py       # train DriftLSTM on simulated drift -> lstm_drift.pt, lstm_norm.npz, outputs/lstm_*.png
$PY pick_clean_icebergs.py        # rank label masks by compact blob shape (helps choose demo tiles)
$PY make_sar_tiles.py             # write sar_tile_0..9.npy from the hardcoded STEMS list
/home/aryan/python/.venv/bin/streamlit run app_2.py
```

## Architecture

- **`cryonav_models.py`**: shared inference module that the app imports. It redefines `TinyUNet` (1→16→32→64, two pool levels, so input sides must be divisible by 4) and `DriftLSTM` (4 features → 2-D drift `dx, dy`). **These classes must stay in sync with the copies in the training scripts.** Each training script defines its own architecture, and `state_dict` loading fails on any mismatch.
- **`build_dataset.py`**: pairs `zenodo_data/images/*.tiff` (16-bit SAR) with `zenodo_data/labels/*.png` by filename stem. It min-max normalizes images to [0,1], resizes them to 64×64 and binarizes the masks. `load_and_split` makes a seeded 85/15 split. The label PNGs are color-coded RGB, and iceberg pixels are purple (R=128, B=64). Some docstrings still say "pixel value 4", but that is stale.
- **`cnn_iceberg_segmentation.py`**: trains the U-Net with a Dice-based loss. It still contains unused synthetic-data generators from v2.0, and the real data comes from `build_dataset.load_and_split`.
- **`lstm_drift_predictor.py`**: trains only on simulated wind/current episodes (24-step windows of 4 features). It saves its normalization stats to `lstm_norm.npz`, and inference must apply them.
- **`app_2.py`**: a single Streamlit script that reruns itself every 1.5 s (`time.sleep` + `st.rerun`) unless paused. Each run does the following:
  1. **Hazard grid (21×35)**: either a synthetic blob field shifted over time, or the live mode. Live mode needs the model files. It loads a random `sar_tile_*.npy`, resizes it to 256×256, runs `segment_sar_tile`, downsamples the mask with `mask_to_grid`, then shifts it by the LSTM's `(dx, dy)` through `cv2.warpAffine`. The LSTM input is a random-walk buffer kept in `st.session_state`.
  2. **Safety buffer**: dilates the grid by the sidebar radius, then clears the cells around the vessel at START and the GOAL cell.
  3. **Pathfinding**: 8-connected A* that does not cut corners.
  4. **Rendering**: a hand-built SVG of the contours and path, plus telemetry metrics. The "confidence" metric is a heuristic based on the slider settings, not a model output.

## Known inconsistencies

- `segment_sar_tile` ignores its `threshold` argument and always uses 0.5.
- `make_sar_tiles.py` uses a 2–98 percentile stretch, but training uses min-max normalization, despite the comment saying they match.
- The app's live branch contains a block marked "temporary debug" that prints the probability stats in the sidebar. Its error message mentions `make_demo_tiles.py`, but the script is actually `make_sar_tiles.py`.
