import numpy as np
import heapq
import time
import cv2
import streamlit as st

import cryonav_models as cn

st.set_page_config(page_title="Project CryoNav - CodeCrew", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #0d1117; color: #c9d1d9; }
    h1, h2, h3 { color: #ffffff !important; font-family: 'Segoe UI', Roboto, sans-serif; }
    div[data-testid="stMetricValue"] { color: #58a6ff !important; font-size: 28px; font-weight: bold; }
    .block-container { padding-top: 1.5rem; padding-left: 1.5rem; padding-right: 1.5rem; max-width: 100%; }
    </style>
""", unsafe_allow_html=True)

st.title("Project CryoNav: Polar Navigation Support System")
st.subheader("Team CodeCrew | SIH Problem Statement 26059")


# ---------- Model loading ----------
@st.cache_resource
def get_models():
    try:
        unet = cn.load_unet("unet_iceberg.pt")
        lstm, x_mean, x_std = cn.load_lstm("lstm_drift.pt", "lstm_norm.npz")
        return unet, lstm, x_mean, x_std
    except FileNotFoundError:
        return None, None, None, None


unet, lstm, x_mean, x_std = get_models()
live_ready = unet is not None and lstm is not None


# ---------- Controls ----------
st.sidebar.header("Navigation Controls")
data_mode = st.sidebar.radio(
    "Data Source",
    ["Simulation (synthetic)", "Live Satellite (CNN + LSTM)"],
    index=0,
    disabled=not live_ready,
)
if not live_ready:
    st.sidebar.warning("Model files not found — run the two training scripts first.")

drift_velocity = st.sidebar.slider("Iceberg Drift Velocity", 0.1, 3.0, 1.2, step=0.1)
safety_radius = st.sidebar.slider("Safety Buffer Radius (Grid Nodes)", 0, 3, 1, step=1)
hazard_intensity = st.sidebar.selectbox("Hazard Intensity", ["Clear Sea", "Moderate", "Dense Pack"], index=2)
# Initialize pause state
if "paused" not in st.session_state:
    st.session_state.paused = False

# Pause/Play button
if st.sidebar.button("Pause" if not st.session_state.paused else "Play"):
    st.session_state.paused = not st.session_state.paused
    st.rerun()  # immediate feedback on the button label

GRID_ROWS, GRID_COLS = 21, 35
START, GOAL = (18, 3), (3, 31)
VESSEL_SAFETY_RADIUS = 2

vessel_cells = {
    (r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)
    if np.hypot(r - START[0], c - START[1]) <= VESSEL_SAFETY_RADIUS
}


# ---------- Synthetic hazard generator ----------
@st.cache_data
def generate_icebergs(intensity):
    np.random.seed(42)
    grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.uint8)
    num_clusters = 4 if intensity == "Clear Sea" else (7 if intensity == "Moderate" else 9)
    for _ in range(num_clusters):
        cx = np.random.randint(3, GRID_ROWS - 3)
        cy = np.random.randint(4, GRID_COLS - 4)
        base_size = np.random.randint(2, 4)
        for _ in range(np.random.randint(2, 3)):
            ox = cx + np.random.randint(-1, 2)
            oy = cy + np.random.randint(-1, 2)
            lobe_size = base_size + np.random.randint(0, 1)
            for x in range(max(0, ox - lobe_size), min(GRID_ROWS, ox + lobe_size)):
                for y in range(max(0, oy - lobe_size), min(GRID_COLS, oy + lobe_size)):
                    if np.hypot(x - ox, y - oy) <= lobe_size:
                        grid[x, y] = 1
    grid[START] = 0; grid[GOAL] = 0
    return grid


# ---------- Hazard field ----------
if data_mode.startswith("Simulation") or not live_ready:
    base_grid = generate_icebergs(hazard_intensity)
    t_offset = int(time.time() * drift_velocity)
    shift_r = int(t_offset * 0.2) % GRID_ROWS
    shift_c = int(t_offset * 0.4) % GRID_COLS

    dynamic_grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.uint8)
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            if base_grid[r, c] != 1:
                continue
            nr, nc = (r + shift_r) % GRID_ROWS, (c + shift_c) % GRID_COLS
            if (nr, nc) in vessel_cells:
                nr, nc = r, c
                if (nr, nc) in vessel_cells:
                    continue
            dynamic_grid[nr, nc] = 1
    sar_tile_for_ui = None
    ice_mask_full = None
    st.sidebar.caption("Simulation mode")

else:
    # Live satellite mode. Expects a sar_tile.npy in the project folder.
    # If missing, synthesize one on the fly for the demo.
    import os, glob, random
    HERE = os.path.dirname(os.path.abspath(__file__))
    tiles = sorted(glob.glob(os.path.join(HERE, "sar_tile_*.npy")))
    if not tiles:
        raise FileNotFoundError(
            "No sar_tile_*.npy files found. Run make_demo_tiles.py first."
        )
    sar_tile = np.load(random.choice(tiles)).astype(np.float32)

    sar_tile = cv2.resize(sar_tile, (256, 256))
    sar_tile_for_ui= sar_tile
    ice_mask_full = cn.segment_sar_tile(unet, sar_tile)

    # temporary debug — remove after diagnosing
    import torch
    with torch.no_grad():
        t = torch.from_numpy(sar_tile[None, None]).float()
        logits = unet(t)
        prob = torch.sigmoid(logits)[0, 0].numpy()
    st.sidebar.caption(
        f"prob min/max/mean: {prob.min():.3f} / {prob.max():.3f} / {prob.mean():.3f}  "
        f"pixels >0.5: {(prob > 0.5).sum()}  >0.3: {(prob > 0.3).sum()}"
)

    st.sidebar.caption(f"tile mean: {sar_tile.mean():.3f}  |  mask px: {int(ice_mask_full.sum())}")
    dynamic_grid = cn.mask_to_grid(ice_mask_full, GRID_ROWS, GRID_COLS)

    # LSTM drift from a rolling wind/current buffer
    if "wind_current_buffer" not in st.session_state or \
       st.session_state["wind_current_buffer"].shape[0] < 24:
        st.session_state["wind_current_buffer"] = np.random.normal(
            0, 1, (24, 4)).astype(np.float32)
    else:
        # Append one new sample each frame (synthetic walk for demo)
        last = st.session_state["wind_current_buffer"][-1]
        new_row = 0.95 * last + np.random.normal(0, 0.1, 4)
        st.session_state["wind_current_buffer"] = np.vstack(
            [st.session_state["wind_current_buffer"][1:], new_row])

    dx, dy = cn.predict_drift_vectors(
        lstm, x_mean, x_std, st.session_state["wind_current_buffer"][-24:])
    M = np.float32([[1, 0, float(dx)], [0, 1, float(dy)]])
    dynamic_grid = cv2.warpAffine(dynamic_grid, M, (GRID_COLS, GRID_ROWS),
                                  flags=cv2.INTER_NEAREST)

    for (r, c) in vessel_cells:
        dynamic_grid[r, c] = 0
    dynamic_grid[START] = 0
    dynamic_grid[GOAL] = 0
    st.sidebar.caption("Live satellite mode")


# ---------- Dilation + vessel carve-out ----------
if safety_radius > 0:
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1 + 2 * safety_radius, 1 + 2 * safety_radius))
    pathfinding_grid = cv2.dilate(dynamic_grid, kernel)
else:
    pathfinding_grid = dynamic_grid.copy()

for (r, c) in vessel_cells:
    pathfinding_grid[r, c] = 0
pathfinding_grid[GOAL] = 0


# ---------- A* ----------
def heuristic(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def a_star_pathfind(grid, start, goal):
    neighbors = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    close_set = set(); came_from = {}
    gscore = {start: 0}; fscore = {start: heuristic(start, goal)}
    oheap = [(fscore[start], start)]
    while oheap:
        _, current = heapq.heappop(oheap)
        if current == goal:
            path = []
            while current in came_from:
                path.append(current); current = came_from[current]
            path.append(start)
            return path[::-1]
        close_set.add(current)
        for i, j in neighbors:
            n = (current[0] + i, current[1] + j)
            if not (0 <= n[0] < GRID_ROWS and 0 <= n[1] < GRID_COLS):
                continue
            if grid[n[0], n[1]] == 1:
                continue
            if i != 0 and j != 0:
                if grid[current[0] + i, current[1]] == 1 or grid[current[0], current[1] + j] == 1:
                    continue
            tentative = gscore[current] + heuristic(current, n)
            if n in close_set and tentative >= gscore.get(n, float("inf")):
                continue
            if tentative < gscore.get(n, float("inf")) or n not in [x[1] for x in oheap]:
                came_from[n] = current
                gscore[n] = tentative
                fscore[n] = tentative + heuristic(n, goal)
                heapq.heappush(oheap, (fscore[n], n))
    return None


calculated_path = a_star_pathfind(pathfinding_grid, START, GOAL)


# ---------- Render ----------
placeholder = st.empty()
with placeholder.container():
    col1, col2 = st.columns([2.4, 1])

    with col1:
        st.write("Live Predictive Radar Interface")
        cell_size = 20
        width, height = GRID_COLS * cell_size, GRID_ROWS * cell_size
        svg = f'<svg width="{width}" height="{height}" style="background:#0b0f19;border:2px solid #1f293d;border-radius:8px;">'
        for x in range(0, width, cell_size):
            svg += f'<line x1="{x}" y1="0" x2="{x}" y2="{height}" stroke="#161b22" stroke-width="0.5"/>'
        for y in range(0, height, cell_size):
            svg += f'<line x1="0" y1="{y}" x2="{width}" y2="{y}" stroke="#161b22" stroke-width="0.5"/>'

        raw_contours, _ = cv2.findContours(dynamic_grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        buf_contours, _ = cv2.findContours(pathfinding_grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        def pts(c):
            return " ".join(f"{p[0][0]*cell_size+cell_size//2},{p[0][1]*cell_size+cell_size//2}" for p in c)

        if safety_radius > 0:
            for c in buf_contours:
                if len(c) > 2:
                    svg += f'<polygon points="{pts(c)}" fill="#ff4b4b" fill-opacity="0.12" stroke="#ff4b4b" stroke-width="2" stroke-opacity="0.5" stroke-linejoin="round"/>'
        for c in raw_contours:
            if len(c) > 2:
                svg += f'<polygon points="{pts(c)}" fill="#e2f1ff" fill-opacity="0.9" stroke="#a5d6ff" stroke-width="2" stroke-linejoin="round"/>'

        if calculated_path:
            path_pts = " ".join(
                f"{c*cell_size+cell_size//2},{r*cell_size+cell_size//2}" for r, c in calculated_path)
            svg += f'<polyline points="{path_pts}" fill="none" stroke="#3fb950" stroke-width="3" stroke-dasharray="5,3"/>'

        sy, sx = START[0]*cell_size + cell_size//2, START[1]*cell_size + cell_size//2
        gy, gx = GOAL[0]*cell_size + cell_size//2, GOAL[1]*cell_size + cell_size//2
        svg += f'<circle cx="{sx}" cy="{sy}" r="7" fill="#f85149" stroke="#fff" stroke-width="1.5"/>'
        svg += f'<text x="{sx+12}" y="{sy+4}" fill="#fff" font-size="10" font-weight="bold">VESSEL</text>'
        svg += f'<circle cx="{gx}" cy="{gy}" r="7" fill="#58a6ff" stroke="#fff" stroke-width="1.5"/>'
        svg += f'<text x="{gx-50}" y="{gy-10}" fill="#fff" font-size="10" font-weight="bold">WAYPOINT</text>'
        svg += '</svg>'
        st.markdown(svg, unsafe_allow_html=True)

        # Segmentation detail panel
        if ice_mask_full is not None and sar_tile_for_ui is not None:
            with st.expander("U-Net segmentation detail"):
                c1, c2 = st.columns(2)
                c1.image(sar_tile_for_ui, caption="Raw SAR tile", clamp=True, use_container_width=True)
                c2.image(ice_mask_full * 255, caption="Predicted ice mask",
                         clamp=True, use_container_width=True)

    with col2:
        st.write("Operational Telemetry")
        if calculated_path:
            st.metric("Route Status", "Optimal Found", delta="Clear Vector Corridor")
            st.metric("Calculated Pass Length", f"{round(len(calculated_path)*2.4,1)} NM")

            base_conf = 98.0
            speed_penalty = (drift_velocity - 1.0) * 12.5 if drift_velocity > 1.0 else 0
            density_penalty = 15.0 if hazard_intensity == "Dense Pack" else (5.0 if hazard_intensity == "Moderate" else 0)
            conf = max(45.0, min(98.0, base_conf - speed_penalty - density_penalty))
            st.metric("AI Trajectory Confidence", f"{round(conf,1)}%",
                      delta="Tracking Stable" if conf > 75 else "High Drift Variance",
                      delta_color="off")
        else:
            st.metric("Route Status", "CRITICAL ACCIDENT RISK",
                      delta="Route Blocked", delta_color="inverse")
            st.metric("Calculated Pass Length", "N/A")
            st.metric("AI Trajectory Confidence", "0%",
                      delta="Data Deficit", delta_color="off")
        
if not st.session_state.paused:
    time.sleep(1.5)
    st.rerun()
