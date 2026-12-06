"""Shared inference helpers for CryoNav. Architectures MUST match training scripts."""
import numpy as np
import torch
import torch.nn as nn
import cv2


def _conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = _conv_block(1, 16)
        self.enc2 = _conv_block(16, 32)
        self.bottleneck = _conv_block(32, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = _conv_block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = _conv_block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        d2 = self.up2(b); d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2); d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.out(d1)


class DriftLSTM(nn.Module):
    def __init__(self, input_size=4, hidden_size=32, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def load_unet(path="unet_iceberg.pt"):
    m = TinyUNet()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()
    return m


def load_lstm(path="lstm_drift.pt", norm_path="lstm_norm.npz"):
    m = DriftLSTM()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()
    stats = np.load(norm_path)
    return m, stats["x_mean"], stats["x_std"]


@torch.no_grad()
def segment_sar_tile(unet, sar_tile, threshold = 0.2):
    t = torch.from_numpy(sar_tile[None, None]).float()
    prob = torch.sigmoid(unet(t))[0, 0].numpy()
    return (prob > 0.5).astype(np.uint8)


@torch.no_grad()
def predict_drift_vectors(lstm, x_mean, x_std, window_features):
    normed = (window_features - x_mean) / x_std
    t = torch.from_numpy(normed[None]).float()
    return lstm(t).numpy()[0]


def mask_to_grid(mask, grid_rows, grid_cols):
    return cv2.resize(mask.astype(np.uint8), (grid_cols, grid_rows),
                      interpolation=cv2.INTER_NEAREST)
