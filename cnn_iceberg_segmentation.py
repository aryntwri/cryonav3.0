"""
Project CryoNav - CNN Iceberg Segmentation (perception stage)
Trains a TinyUNet on synthetic SAR-style tiles, saves weights + training curve.
"""
import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os, torch
torch.set_num_threads(max(1, os.cpu_count() // 2))

torch.manual_seed(3)
np.random.seed(3)

IMG_SIZE = 64
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Synthetic SAR tile + ground-truth mask
# ---------------------------------------------------------------------------
def _point_in_polygon(px, py, poly):
    n = len(poly); inside = False
    x1, y1 = poly[0]
    for i in range(1, n + 1):
        x2, y2 = poly[i % n]
        if py > min(y1, y2):
            if py <= max(y1, y2):
                if px <= max(x1, x2):
                    xinters = px + 1
                    if y1 != y2:
                        xinters = (py - y1) * (x2 - x1) / (y2 - y1) + x1
                    if x1 == x2 or px <= xinters:
                        inside = not inside
        x1, y1 = x2, y2
    return inside


def make_iceberg_mask(size):
    """
    Returns a continuous backscatter field (not binary) that looks
    like real SAR imagery: bright rim, textured interior, speckle.
    """
    # Start with pure ocean noise
    ocean = np.random.normal(0.25, 0.08, (size, size))
    
    # Generate the iceberg footprint (keep your polygon logic)
    footprint = np.zeros((size, size), dtype=np.float32)
    # ... your existing polygon rasterization into `footprint` ...
    
    # Distance transform to find edge vs interior
    footprint_uint8 = (footprint > 0.5).astype(np.uint8)
    dist_from_edge = cv2.distanceTransform(footprint_uint8, cv2.DIST_L2, 5)
    
    # Build a realistic iceberg backscatter field:
    # - Interior: moderate backscatter with texture
    # - Edge: bright specular reflection (high backscatter)
    # - Just outside: shadow zone (low backscatter)
    interior = np.random.normal(0.6, 0.15, (size, size))
    edge_boost = np.exp(-dist_from_edge / 2.0) * 0.4  # bright rim
    iceberg_field = np.clip(interior + edge_boost, 0, 1.5)
    
    # Shadow zone: 1-2 pixels outside the edge
    dilated = cv2.dilate(footprint_uint8, np.ones((5,5), np.uint8))
    shadow = (dilated == 1) & (footprint_uint8 == 0)
    iceberg_field[shadow] *= 0.3  # darker
    
    # Combine ocean and iceberg
    combined = np.where(footprint > 0.5, iceberg_field, ocean)
    
    # Add SAR speckle (multiplicative, gamma-distributed)
    speckle = np.random.gamma(shape=3.0, scale=1.0/3.0, size=(size, size))
    noisy = combined * speckle
    
    # Light blur to mimic sensor resolution
    noisy = cv2.GaussianBlur(noisy, (3, 3), 0.8)
    
    # Add faint ocean wave texture
    wave_pattern = 0.03 * np.sin(np.linspace(0, 15*np.pi, size))[:, None]
    noisy += wave_pattern
    
    return np.clip(noisy, 0, 1.5).astype(np.float32), footprint.astype(np.float32)

def mask_to_sar_image(mask):
    ocean_base = np.random.normal(0.25, 0.03, size=mask.shape)
    iceberg_base = np.random.normal(0.8, 0.05, size=mask.shape)
    clean = np.where(mask > 0.5, iceberg_base, ocean_base)
    speckle = np.random.gamma(shape=4.0, scale=1.0 / 4.0, size=mask.shape)
    noisy = np.clip(clean * speckle, 0, 1.5)
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32)
    kernel /= kernel.sum()
    padded = np.pad(noisy, 1, mode="edge")
    blurred = np.zeros_like(noisy)
    for i in range(3):
        for j in range(3):
            blurred += kernel[i, j] * padded[i:i + noisy.shape[0], j:j + noisy.shape[1]]
    return blurred.astype(np.float32)


def build_dataset(n_samples, size=IMG_SIZE):
    X, Y = [], []
    for _ in range(n_samples):
        mask = make_iceberg_mask(size)
        img = mask_to_sar_image(mask)
        X.append(img[None, :, :])
        Y.append(mask[None, :, :])
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


from build_dataset import load_and_split

print("Loading real Sentinel-1 SAR tiles...")
X_train, Y_train, X_test, Y_test = load_and_split("zenodo_data", img_size=64)

X_train_t = torch.from_numpy(X_train).float()
Y_train_t = torch.from_numpy(Y_train).float()
X_test_t = torch.from_numpy(X_test).float()
Y_test_t = torch.from_numpy(Y_test).float()
print(f"Train: {X_train_t.shape}  Test: {X_test_t.shape}")


# ---------------------------------------------------------------------------
# TinyUNet
# ---------------------------------------------------------------------------
def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = conv_block(1, 16)
        self.enc2 = conv_block(16, 32)
        self.bottleneck = conv_block(32, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = conv_block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = conv_block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        d2 = self.up2(b); d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2); d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.out(d1)


model = TinyUNet()
optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)

pos_pixels = Y_train_t.sum().item()
neg_pixels = Y_train_t.numel() - pos_pixels
raw_ratio = neg_pixels / max(1, pos_pixels)
pos_weight_value = min(raw_ratio, 5.0)
pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32)
print(f"Class balance: raw ratio = {raw_ratio:.2f}, capped pos_weight = {pos_weight_value:.2f}")


def dice_score(pred_logits, target, eps=1e-6):
    pred = (torch.sigmoid(pred_logits) > 0.5).float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((2 * inter + eps) / (union + eps)).mean().item()

def dice_loss(pred_logits, target, eps=1e-6):
    """Differentiable soft-Dice for training (uses probabilities, not
    thresholded predictions)."""
    prob = torch.sigmoid(pred_logits)
    inter = (prob * target).sum(dim=(1, 2, 3))
    union = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return 1 - ((2 * inter + eps) / (union + eps)).mean()


EPOCHS, BATCH = 30, 64
n = X_train_t.shape[0]
train_losses, test_dice = [], []

for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(n)
    epoch_loss = 0.0
    for i in range(0, n, BATCH):
        idx = perm[i:i + BATCH]
        xb, yb = X_train_t[idx], Y_train_t[idx]
        optimizer.zero_grad()
        logits = model(xb)
        bce = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight)   
        loss = 0.6 * bce + 0.4 * dice_loss(logits, yb)                              
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * len(idx)
    epoch_loss /= n
    train_losses.append(epoch_loss)

    model.eval()
    with torch.no_grad():
        d = dice_score(model(X_test_t), Y_test_t)
    test_dice.append(d)

    if epoch % 5 == 0 or epoch == 1:
        print(f"epoch {epoch:3d}  train_bce={epoch_loss:.4f}  test_dice={d:.3f}")

print(f"\nFinal segmentation Dice: {test_dice[-1]:.3f}")


# ---------------------------------------------------------------------------
# Save + visualize
# ---------------------------------------------------------------------------
torch.save(model.state_dict(), "unet_iceberg.pt")   # overwrites the synthetic one
print("Saved unet_iceberg.pt (trained on real Zenodo SAR data)")

plt.figure(figsize=(6, 4))
plt.plot(train_losses, label="train BCE")
plt.plot(test_dice, label="test Dice")
plt.xlabel("epoch"); plt.title("CNN Segmentation - Training Curve"); plt.legend()
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/cnn_training_curve.png", dpi=150); plt.close()

model.eval()
with torch.no_grad():
    sample_pred = torch.sigmoid(model(X_test_t[:4])).numpy()

fig, axes = plt.subplots(3, 4, figsize=(12, 9))
for col in range(4):
    axes[0, col].imshow(X_test[col, 0], cmap="gray"); axes[0, col].set_title(f"Input #{col+1}")
    axes[1, col].imshow(Y_test[col, 0], cmap="Blues"); axes[1, col].set_title("Ground truth")
    axes[2, col].imshow(sample_pred[col, 0], cmap="Blues"); axes[2, col].set_title("Predicted")
    for row in range(3):
        axes[row, col].axis("off")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/cnn_sample_predictions.png", dpi=150); plt.close()

print(f"Saved: unet_iceberg.pt, {OUT_DIR}/cnn_training_curve.png, {OUT_DIR}/cnn_sample_predictions.png")
