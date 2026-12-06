"""
Project CryoNav - LSTM Iceberg Drift Predictor (prediction stage)
Learns (wind, current) -> displacement (dx, dy).
"""
import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(7)
np.random.seed(7)

OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

WIND_FACTOR = 0.03
EKMAN_ANGLE_DEG = 25.0
NOISE_STD = 0.05


def rotate(vec, deg):
    theta = np.radians(deg)
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta),  np.cos(theta)]])
    return vec @ rot.T


def simulate_episode(steps):
    wind = np.zeros((steps, 2)); current = np.zeros((steps, 2))
    wind[0] = np.random.uniform(-8, 8, size=2)
    current[0] = np.random.uniform(-1.5, 1.5, size=2)
    for t in range(1, steps):
        wind[t] = 0.92 * wind[t - 1] + np.random.normal(0, 1.0, size=2)
        current[t] = 0.95 * current[t - 1] + np.random.normal(0, 0.15, size=2)
    wind_component = WIND_FACTOR * rotate(wind, EKMAN_ANGLE_DEG)
    drift = current + wind_component + np.random.normal(0, NOISE_STD, size=(steps, 2))
    return wind, current, drift


def build_dataset(n_episodes, steps, window):
    X, Y = [], []
    for _ in range(n_episodes):
        wind, current, drift = simulate_episode(steps)
        features = np.concatenate([wind, current], axis=1)
        for t in range(window, steps):
            X.append(features[t - window:t])
            Y.append(drift[t])
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


WINDOW, STEPS = 24, 250
N_TRAIN_EP, N_TEST_EP = 60, 10

X_train, Y_train = build_dataset(N_TRAIN_EP, STEPS, WINDOW)
X_test, Y_test = build_dataset(N_TEST_EP, STEPS, WINDOW)

x_mean = X_train.mean(axis=(0, 1))
x_std = X_train.std(axis=(0, 1)) + 1e-6
X_train = (X_train - x_mean) / x_std
X_test = (X_test - x_mean) / x_std

X_train_t = torch.from_numpy(X_train); Y_train_t = torch.from_numpy(Y_train)
X_test_t = torch.from_numpy(X_test);   Y_test_t = torch.from_numpy(Y_test)

print(f"Train: {X_train_t.shape}  Test: {X_test_t.shape}")


class DriftLSTM(nn.Module):
    def __init__(self, input_size=4, hidden_size=32, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


model = DriftLSTM()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

EPOCHS, BATCH = 40, 128
n = X_train_t.shape[0]
train_losses, test_losses = [], []

for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(n)
    epoch_loss = 0.0
    for i in range(0, n, BATCH):
        idx = perm[i:i + BATCH]
        xb, yb = X_train_t[idx], Y_train_t[idx]
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward(); optimizer.step()
        epoch_loss += loss.item() * len(idx)
    epoch_loss /= n
    train_losses.append(epoch_loss)

    model.eval()
    with torch.no_grad():
        test_loss = loss_fn(model(X_test_t), Y_test_t).item()
    test_losses.append(test_loss)

    if epoch % 5 == 0 or epoch == 1:
        print(f"epoch {epoch:3d}  train_mse={epoch_loss:.4f}  test_mse={test_loss:.4f}")


model.eval()
with torch.no_grad():
    test_pred = model(X_test_t).numpy()
test_true = Y_test_t.numpy()
rmse = np.sqrt(np.mean((test_pred - test_true) ** 2))
baseline = np.sqrt(np.mean((test_true - test_true.mean(axis=0)) ** 2))
print(f"\nTest RMSE: {rmse:.4f}  (baseline: {baseline:.4f})")

# Save weights + normalization stats
torch.save(model.state_dict(), "lstm_drift.pt")
np.savez("lstm_norm.npz", x_mean=x_mean, x_std=x_std)

# Training curve
plt.figure(figsize=(6, 4))
plt.plot(train_losses, label="train MSE"); plt.plot(test_losses, label="test MSE")
plt.xlabel("epoch"); plt.title("LSTM Drift Predictor - Training Curve"); plt.legend()
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/lstm_training_curve.png", dpi=150); plt.close()

# Predicted vs actual drift path
one_wind, one_current, one_drift_true = simulate_episode(STEPS)
one_features_norm = (np.concatenate([one_wind, one_current], axis=1) - x_mean) / x_std

preds = []
with torch.no_grad():
    for t in range(WINDOW, STEPS):
        w = torch.from_numpy(one_features_norm[t - WINDOW:t]).unsqueeze(0).float()
        preds.append(model(w).numpy()[0])
preds = np.array(preds)
true_path = np.cumsum(one_drift_true[WINDOW:], axis=0)
pred_path = np.cumsum(preds, axis=0)

plt.figure(figsize=(6, 6))
plt.plot(true_path[:, 0], true_path[:, 1], label="Actual", linewidth=2)
plt.plot(pred_path[:, 0], pred_path[:, 1], "--", label="LSTM predicted", linewidth=2)
plt.scatter([true_path[0, 0]], [true_path[0, 1]], c="green", zorder=5, label="Start")
plt.xlabel("X (km)"); plt.ylabel("Y (km)"); plt.axis("equal"); plt.legend()
plt.title("Predicted vs Actual Drift Path")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/lstm_drift_path.png", dpi=150); plt.close()

print(f"Saved: lstm_drift.pt, lstm_norm.npz, {OUT_DIR}/*.png")
