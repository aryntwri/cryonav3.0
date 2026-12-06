"""
Find tiles where the iceberg mask is COMPACT BLOBS, not stripes.

Strategy: use connected component analysis on the label mask.
A tile with a real iceberg has a large connected component whose
bounding box is roughly square (aspect ratio near 1) and whose
fill ratio (component area / bbox area) is high (0.5-1.0).
Stripes have extreme aspect ratios and low fill ratios.
"""
import cv2
import os
import numpy as np

LAB_DIR = "zenodo_data/labels"
TOP_N = 10
MIN_PIXELS = 300       # ignore tiny specks
MIN_ASPECT = 0.6       # bounding box at least 60% as wide as tall
MAX_ASPECT = 1.6       # and no more than 160%
MIN_FILL = 0.35        # blob fills at least 35% of its bbox

candidates = []

for f in sorted(os.listdir(LAB_DIR)):
    if not f.endswith(".png"):
        continue
    lab = cv2.imread(os.path.join(LAB_DIR, f), cv2.IMREAD_UNCHANGED)
    if lab is None or lab.ndim != 3:
        continue

    mask = ((lab[..., 0] == 128) & (lab[..., 2] == 64)).astype(np.uint8)
    if mask.sum() < MIN_PIXELS:
        continue

    # connected components
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best_score = 0.0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < MIN_PIXELS:
            continue
        aspect = w / max(1, h)
        if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
            continue
        fill = area / max(1, w * h)
        if fill < MIN_FILL:
            continue
        # score: prefer compact blobs
        score = area * fill
        best_score = max(best_score, score)

    if best_score > 0:
        pct = 100.0 * mask.sum() / mask.size
        candidates.append((best_score, pct, os.path.splitext(f)[0]))

candidates.sort(reverse=True)

print(f"Found {len(candidates)} tiles with compact iceberg blobs.")
print(f"{'rank':>4}  {'score':>8}  {'iceberg %':>10}  stem")
print("-" * 80)
for i, (score, pct, stem) in enumerate(candidates[:TOP_N], 1):
    print(f"{i:>4}  {score:>8.0f}  {pct:>9.2f}%  {stem}")

with open("clean_iceberg_stems.txt", "w") as out:
    for score, pct, stem in candidates[:TOP_N]:
        out.write(stem + "\n")
print(f"\nTop {TOP_N} stems written to clean_iceberg_stems.txt")
