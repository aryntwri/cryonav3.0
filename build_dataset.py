"""
Project CryoNav - Real SAR Dataset Loader
==========================================
Pairs Sentinel-1 GRD tiles (from the Zenodo Sentinel-1 Semantic
Segmentation dataset) with their pixel-level label masks and produces
numpy arrays suitable for training the TinyUNet in
cnn_iceberg_segmentation.py.

Folder layout expected:
    zenodo_data/
        images/    *.tiff  (16-bit SAR backscatter)
        labels/    *.png   (annotation masks; pixel value 4 = iceberg)

Both folders must contain files with identical basenames (only the
extension differs). This was verified for 5011 tiles.
"""

import os
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------         # pixel value in the label PNG that marks icebergs
DEFAULT_IMG_SIZE = 64      # TinyUNet was built for 64x64 input


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------
def load_real_dataset(data_dir,
                      img_size=DEFAULT_IMG_SIZE,
                      include_empty=True,
                      verbose=True):
    """
    Walk data_dir/images and data_dir/labels, pair files by basename,
    normalize SAR tiles to [0, 1], binarize labels, and return two
    float32 arrays.

    Parameters
    ----------
    data_dir : str
        Path to the folder containing 'images/' and 'labels/'.
    img_size : int
        Side length to resize each tile to.
    iceberg_value : int
        Pixel value in the label PNG that represents an iceberg.
        Zenodo Sentinel-1 dataset uses 4.
    include_empty : bool
        If True, keep tiles whose mask has no iceberg pixels (needed to
        teach the model what "no iceberg" looks like). If False, drop
        them (smaller, more balanced dataset).
    verbose : bool
        Print progress counts.

    Returns
    -------
    X : np.ndarray, shape (N, 1, img_size, img_size), float32 in [0, 1]
    Y : np.ndarray, shape (N, 1, img_size, img_size), float32 in {0, 1}
    """
    img_dir = os.path.join(data_dir, "images")
    lab_dir = os.path.join(data_dir, "labels")

    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Missing images folder: {img_dir}")
    if not os.path.isdir(lab_dir):
        raise FileNotFoundError(f"Missing labels folder: {lab_dir}")

    # ----- Index both folders by stem (filename without extension) -----
    IMG_EXTS = {".tiff", ".tif", ".png", ".jp2"}
    LAB_EXTS = {".png", ".tif", ".tiff"}

    def index_by_stem(directory, allowed_exts):
        index = {}
        for fname in os.listdir(directory):
            stem, ext = os.path.splitext(fname)
            if ext.lower() in allowed_exts:
                index[stem] = os.path.join(directory, fname)
        return index

    img_index = index_by_stem(img_dir, IMG_EXTS)
    lab_index = index_by_stem(lab_dir, LAB_EXTS)

    common_stems = sorted(set(img_index) & set(lab_index))

    if verbose:
        print(f"[build_dataset] images indexed: {len(img_index)}")
        print(f"[build_dataset] labels indexed: {len(lab_index)}")
        print(f"[build_dataset] paired tiles:   {len(common_stems)}")

    if not common_stems:
        raise RuntimeError(
            f"No paired tiles found in {data_dir}. "
            f"Check that images/ and labels/ share matching basenames."
        )

    X, Y = [], []
    skipped_flat = 0
    skipped_empty = 0
    skipped_read = 0

    for stem in common_stems:
        # ---- Load SAR image ----
        sar = cv2.imread(img_index[stem], cv2.IMREAD_UNCHANGED)
        if sar is None:
            skipped_read += 1
            continue

        # Some Zenodo tiles might be saved as 3-channel images; collapse
        if sar.ndim == 3:
            sar = sar[..., 0]

        sar = sar.astype(np.float32)

        # Skip constant-value tiles (sensor dropouts)
        if sar.max() - sar.min() < 1e-6:
            skipped_flat += 1
            continue

        # Min-max normalize to [0, 1] — matches what the U-Net expects
        sar = (sar - sar.min()) / (sar.max() - sar.min())

        if sar.shape[0] != img_size or sar.shape[1] != img_size:
            sar = cv2.resize(sar, (img_size, img_size),
                             interpolation=cv2.INTER_AREA)

        # ---- Load label mask ----
        # ---- Load label mask (RGB-coded) ----
        label = cv2.imread(lab_index[stem], cv2.IMREAD_UNCHANGED)
        if label is None:
            skipped_read += 1
            continue
        if label.ndim == 2:
            label = np.stack([label, np.zeros_like(label), np.zeros_like(label)], axis=-1)

        if label.shape[0] != img_size or label.shape[1] != img_size:
            label = cv2.resize(label, (img_size, img_size),
                       interpolation=cv2.INTER_NEAREST)

# Iceberg = purple (R=128, B=64) in this Zenodo variant
        r = label[..., 0]
        b = label[..., 2]
        binary_mask = ((r == 128) & (b == 64)).astype(np.float32)

        # Zenodo label PNGs use RGB color coding:
        #   iceberg  = (R=128, B=64)  → purple
        #   background / other classes are other colors
        r = label[..., 0]
        b = label[..., 2]
        binary_mask = ((r == 128) & (b == 64)).astype(np.float32)

        # ---- Optional filtering ----
        if not include_empty and binary_mask.sum() == 0:
            skipped_empty += 1
            continue

                # 4x augmentation — SAR is rotation-invariant, so flips and
        # 180-degree rotations are label-preserving.
        for variant in range(4):
            if variant == 0:
                aug_sar, aug_mask = sar, binary_mask
            elif variant == 1:
                aug_sar, aug_mask = np.fliplr(sar), np.fliplr(binary_mask)
            elif variant == 2:
                aug_sar, aug_mask = np.flipud(sar), np.flipud(binary_mask)
            else:  # variant == 3
                aug_sar = np.flipud(np.fliplr(sar))
                aug_mask = np.flipud(np.fliplr(binary_mask))

            X.append(np.ascontiguousarray(aug_sar)[None, :, :])
            Y.append(np.ascontiguousarray(aug_mask)[None, :, :])

    if verbose:
        print(f"[build_dataset] kept {len(X)} tiles")
        if skipped_flat:
            print(f"[build_dataset]   skipped {skipped_flat} flat/blank tiles")
        if skipped_empty:
            print(f"[build_dataset]   skipped {skipped_empty} empty-mask tiles")
        if skipped_read:
            print(f"[build_dataset]   skipped {skipped_read} unreadable files")

    if not X:
        raise RuntimeError(
            "Zero usable tiles after filtering. Try include_empty=True, "
            "or verify that iceberg_value matches your label encoding."
        )

    return (np.array(X, dtype=np.float32),
            np.array(Y, dtype=np.float32))


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------
def load_and_split(data_dir,
                   img_size=DEFAULT_IMG_SIZE,
                   test_size=0.15,
                   seed=42,
                   include_empty=True,
                   verbose=True):
    """
    Load the dataset and split into train/test using a seeded shuffle.

    Returns
    -------
    X_train, Y_train, X_test, Y_test
    """
    X, Y = load_real_dataset(
        data_dir,
        img_size=img_size,
        include_empty=include_empty,
        verbose=verbose,
    )

    n = len(X)
    if n == 0:
        raise RuntimeError("Empty dataset after loading.")

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)

    n_test = max(1, int(n * test_size))
    test_idx = idx[:n_test]
    train_idx = idx[n_test:]

    X_train, Y_train = X[train_idx], Y[train_idx]
    X_test,  Y_test  = X[test_idx],  Y[test_idx]

    if verbose:
        print(f"[build_dataset] train: {X_train.shape}  test: {X_test.shape}")
        pos_train = Y_train.sum() / max(1, Y_train.size)
        pos_test = Y_test.sum() / max(1, Y_test.size)
        print(f"[build_dataset] iceberg pixel fraction "
              f"(train): {pos_train:.4f}  (test): {pos_test:.4f}")

    return X_train, Y_train, X_test, Y_test


# ---------------------------------------------------------------------------
# Quick self-test when run as a script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Running build_dataset self-test on 'zenodo_data/' ...")
    X_train, Y_train, X_test, Y_test = load_and_split(
        "zenodo_data", img_size=64, include_empty=True,
    )
    print(f"\nDataset loaded successfully.")
    print(f"  X_train: {X_train.shape}  dtype={X_train.dtype}")
    print(f"  Y_train: {Y_train.shape}  unique={np.unique(Y_train)}")
    print(f"  X_test:  {X_test.shape}")
    print(f"  Y_test:  {Y_test.shape}  unique={np.unique(Y_test)}")
