"""
Make demo SAR tiles for the Streamlit app.
Reads 10 hand-picked Zenodo tiles with the highest iceberg coverage
and writes sar_tile_0.npy ... sar_tile_9.npy in the current folder.
"""
import cv2
import os
import numpy as np

# The 10 stems you picked
STEMS = [
    "s1a-iw-grd-vv-20181221t214853-20181221t214918-025129-02c65e-001-51",
    "s1a-iw-grd-vv-20220130t222611-20220130t222638-041696-04f609-001-32",
    "s1a-iw-grd-vv-20220130t222611-20220130t222638-041696-04f609-001-63",
    "s1a-iw-grd-vv-20220130t222611-20220130t222638-041696-04f609-001-46",
    "s1a-iw-grd-vv-20220131t080653-20220131t080718-041702-04f63c-001-27",
    "s1a-iw-grd-vv-20220201t080652-20220201t080718-041716-04f6be-001-52",
    "s1a-iw-grd-vv-20220201t112322-20220201t112351-041718-04f6ce-001-20",
    "s1a-iw-grd-vv-20220224t154918-20220224t154943-042057-05028f-001-35",
    "s1a-iw-grd-vv-20220304t052117-20220304t052142-042167-05064c-001-40",
    "s1a-iw-grd-vv-20220426t085549-20220426t085618-042942-05205f-001-41",
]

IMG_DIR  = "zenodo_data/images"
LAB_DIR  = "zenodo_data/labels"

print(f"{'idx':>3}  {'iceberg %':>10}  {'mean':>6}  status")
print("-" * 60)

for i, stem in enumerate(STEMS):
    img_path = os.path.join(IMG_DIR, stem + ".tiff")
    lab_path = os.path.join(LAB_DIR, stem + ".png")

    if not os.path.exists(img_path):
        print(f"{i:>3}  {'-':>10}  {'-':>6}  MISSING {img_path}")
        continue

    # ---- Load SAR image ----
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    if img is None:
        print(f"{i:>3}  {'-':>10}  {'-':>6}  UNREADABLE")
        continue
    if img.ndim == 3:
        img = img[..., 0]

    # ---- Percentile stretch (matches the Zenodo loader normalization) ----
    lo, hi = np.percentile(img, [2, 98])
    img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)

    # ---- Save ----
    out_path = f"sar_tile_{i}.npy"
    np.save(out_path, img)

    # ---- Report iceberg % from the paired label (just for the log) ----
    pct = 0.0
    if os.path.exists(lab_path):
        lab = cv2.imread(lab_path, cv2.IMREAD_UNCHANGED)
        if lab is not None and lab.ndim == 3:
            r = lab[..., 0]; b = lab[..., 2]
            pct = 100.0 * ((r == 128) & (b == 64)).sum() / lab[..., 0].size

    print(f"{i:>3}  {pct:>9.2f}%  {img.mean():>6.3f}  saved {out_path}")

print("\nDone. 10 tiles written: sar_tile_0.npy ... sar_tile_9.npy")
