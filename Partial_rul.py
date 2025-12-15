#!/usr/bin/env python3
"""
Partial-Life RUL Prediction (Real-Time Simulation)
--------------------------------------------------
✅ Uses pretrained Autoencoder for HI extraction
✅ Processes only first N days of data (partial dataset)
✅ Predicts RUL using pretrained MLP from full run
✅ Includes diagnostic RUL vs Observed Days plot
"""

import os
import numpy as np
import pandas as pd
import joblib
from scipy.io import loadmat
from scipy.signal import hilbert
from datetime import datetime
from scipy.stats import skew, kurtosis
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# -------------------------------------------------------------
# Configuration
# -------------------------------------------------------------
CONFIG = {
    "data_dir": "WindTurbineHighSpeedBearingPrognosis-Data-main",
    "autoencoder_model": "autoencoder_model.pkl",
    "rul_model": "best_predictive_rul_50d.pth",
    "rul_scalers": "rul_scalers_50d.npz",
    "threshold_file": "threshold.txt",
    "num_days": 20,       # number of .mat files to use for partial inference
    "fs": 97656,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# -------------------------------------------------------------
# Classes
# -------------------------------------------------------------
class Autoencoder:
    """Simple feed-forward Autoencoder"""
    def __init__(self, input_dim, encoding_dim=16, bottleneck_dim=1):
        np.random.seed(42)
        self.W1 = np.random.randn(input_dim, encoding_dim) * np.sqrt(2. / input_dim)
        self.b1 = np.zeros(encoding_dim)
        self.W2 = np.random.randn(encoding_dim, bottleneck_dim) * np.sqrt(2. / encoding_dim)
        self.b2 = np.zeros(bottleneck_dim)
        self.W3 = np.random.randn(bottleneck_dim, encoding_dim) * np.sqrt(2. / bottleneck_dim)
        self.b3 = np.zeros(encoding_dim)
        self.W4 = np.random.randn(encoding_dim, input_dim) * np.sqrt(2. / encoding_dim)
        self.b4 = np.zeros(input_dim)

    def relu(self, x): return np.maximum(0, x)
    def forward(self, x):
        a1 = self.relu(np.dot(x, self.W1) + self.b1)
        z2 = np.dot(a1, self.W2) + self.b2
        a3 = self.relu(np.dot(z2, self.W3) + self.b3)
        return np.dot(a3, self.W4) + self.b4
    def compute_reconstruction_error(self, X):
        return np.mean((X - self.forward(X))**2, axis=1)

class RULMLP(nn.Module):
    """Feed-forward MLP for RUL prediction"""
    def __init__(self, input_dim=3, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
    def forward(self, x): return self.net(x).squeeze(-1)

# -------------------------------------------------------------
# Utility Functions
# -------------------------------------------------------------
def parse_date_from_filename(filename):
    return datetime.strptime(filename.split('-')[1].split('.')[0], '%Y%m%dT%H%M%SZ')

def extract_features(v):
    rms = np.sqrt(np.mean(v**2))
    abs_mean = np.mean(np.abs(v))
    return {
        "Mean": np.mean(v),
        "Std": np.std(v, ddof=1),
        "Skewness": skew(v, bias=False),
        "Kurtosis": kurtosis(v, fisher=False, bias=True),
        "Peak2Peak": np.ptp(v),
        "RMS": rms,
        "CrestFactor": np.max(v) / rms,
        "ShapeFactor": rms / abs_mean,
        "ImpulseFactor": np.max(v) / abs_mean,
        "MarginFactor": np.max(v) / (abs_mean**2),
        "Energy": np.sum(v**2),
    }

# -------------------------------------------------------------
# Step 1 — Generate Partial Health Indicator
# -------------------------------------------------------------
def generate_partial_HI(cfg):
    print(f"🔍 Generating Health Indicator using first {cfg['num_days']} days...")
    data = joblib.load(cfg["autoencoder_model"])
    autoencoder, selected_features = data["autoencoder"], data["selected_features"]
    print(f"✅ Loaded autoencoder trained on features: {selected_features}")

    files = sorted([f for f in os.listdir(cfg["data_dir"]) if f.endswith(".mat")])[:cfg["num_days"]]
    features, dates = [], []
    for file in files:
        v = loadmat(os.path.join(cfg["data_dir"], file))["vibration"].ravel()
        v_env = np.abs(hilbert(v))
        feat = extract_features(v_env)
        dates.append(parse_date_from_filename(file))
        features.append(feat)

    df = pd.DataFrame(features, index=dates).rolling(window=6, min_periods=1).mean()
    X = df[selected_features]

    # Normalize using saved mean/std if available
    if os.path.exists("train_mean.npy") and os.path.exists("train_std.npy"):
        train_mean, train_std = np.load("train_mean.npy"), np.load("train_std.npy")
        X = (X - train_mean) / train_std
    else:
        X = (X - X.mean()) / X.std(ddof=1)
    X = X.fillna(0).values

    # Compute reconstruction error (HI)
    hi_partial = pd.Series(autoencoder.compute_reconstruction_error(X)).rolling(6, min_periods=1).mean().values
    HI_max_train = np.load("HI_max_train.npy") if os.path.exists("HI_max_train.npy") else np.max(hi_partial)
    hi_partial = (hi_partial - np.min(hi_partial)) / (HI_max_train + 1e-8)

    print(f"✅ Partial HI computed for {len(hi_partial)} days.")
    return hi_partial, df.index

# -------------------------------------------------------------
# Step 2 — Predict RUL from Partial HI
# -------------------------------------------------------------
def predict_rul_from_HI(hi_partial, cfg):
    with open(cfg["threshold_file"]) as f:
        threshold = float(f.read().strip())

    scaler_data = np.load(cfg["rul_scalers"])
    X_min, X_max, Y_min, Y_max = scaler_data["X_min"], scaler_data["X_max"], scaler_data["Y_min"], scaler_data["Y_max"]

    model = RULMLP(input_dim=3).to(cfg["device"])
    model.load_state_dict(torch.load(cfg["rul_model"], map_location=cfg["device"]))
    model.eval()

    HI_norm = 1 - ((hi_partial - hi_partial.min()) / (hi_partial.max() - hi_partial.min() + 1e-8))
    dHI = np.gradient(HI_norm)
    t_norm = np.arange(len(HI_norm)) / 50.0

    latest = np.array([[HI_norm[-1], dHI[-1], t_norm[-1]]])
    latest_scaled = (latest - X_min) / (X_max - X_min + 1e-12)

    with torch.no_grad():
        pred_scaled = model(torch.from_numpy(latest_scaled).float().to(cfg["device"])).cpu().numpy()
    pred_rul = pred_scaled * (Y_max - Y_min) + Y_min
    return float(np.squeeze(pred_rul)), HI_norm

# -------------------------------------------------------------
# Step 3 — Predict RUL Progressively (Diagnostic)
# -------------------------------------------------------------
def predict_realtime_rul(days_of_data, model, X_scaler, Y_scaler, hi_df, threshold, cfg):
    HI = hi_df["HealthIndicator"].values[:days_of_data].astype(np.float32)
    HI_norm = 1 - ((HI - HI.min()) / (HI.max() - HI.min() + 1e-8))
    dHI = np.gradient(HI_norm)
    t_norm = np.arange(len(HI_norm)) / len(hi_df)
    X = np.stack([HI_norm, dHI, t_norm], axis=1)
    X_scaled = X_scaler.transform(X)
    with torch.no_grad():
        pred_scaled = model(torch.from_numpy(X_scaled).float().to(cfg["device"])).cpu().numpy()
    pred_rul = Y_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()[-1]
    return float(np.squeeze(pred_rul)), HI_norm

# -------------------------------------------------------------
# Main Execution
# -------------------------------------------------------------
if __name__ == "__main__":
    # Generate partial HI
    hi_partial, dates = generate_partial_HI(CONFIG)
    pred_rul, HI_norm = predict_rul_from_HI(hi_partial, CONFIG)
    print(f"\n📅 Using first {CONFIG['num_days']} days → Predicted RUL: {pred_rul:.2f} days remaining")

    # Plot partial HI
    plt.figure(figsize=(10, 5))
    plt.plot(dates, HI_norm, label="Normalized HI (Partial Data)", lw=2)
    plt.axvline(dates[-1], color="r", ls="--", label="Prediction Point")
    plt.xlabel("Date / Time")
    plt.ylabel("Normalized Health Indicator")
    plt.title(f"Partial-Life Health Indicator ({CONFIG['num_days']} days)")
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

    # Load model + scalers for progressive test
    scalers = np.load("rul_scalers_50d.npz")
    class SimpleScaler:
        def __init__(self, min_vals, max_vals): self.min, self.max = min_vals, max_vals
        def transform(self, X): return (X - self.min) / (self.max - self.min + 1e-8)
        def inverse_transform(self, X): return X * (self.max - self.min + 1e-8) + self.min
    X_scaler, Y_scaler = SimpleScaler(scalers["X_min"], scalers["X_max"]), SimpleScaler(scalers["Y_min"], scalers["Y_max"])

    model = RULMLP(input_dim=3)
    model.load_state_dict(torch.load("best_predictive_rul_50d.pth", map_location="cpu"))
    model.eval()

    hi_df = pd.read_csv("health_indicator.csv")
    with open("threshold.txt") as f: threshold = float(f.read().strip())
    print(f"✅ Loaded full HI data ({len(hi_df)} days), threshold={threshold:.3f}")

    # Progressive partial RUL test
    print("\n🔍 Progressive RUL Prediction Test:")
    days_list, rul_list = [], []
    for days in [10, 20, 30, 40, 45]:
        r, _ = predict_realtime_rul(days, model, X_scaler, Y_scaler, hi_df, threshold, CONFIG)
        print(f"📅 After {days} days → Predicted RUL: {r:5.2f} days")
        days_list.append(days); rul_list.append(r)

    plt.figure(figsize=(8,4))
    plt.plot(days_list, rul_list, "bo-", lw=2)
    plt.title("Predicted RUL vs Observed Days")
    plt.xlabel("Observed Days"); plt.ylabel("Predicted Remaining Useful Life (days)")
    plt.grid(True); plt.tight_layout(); plt.show()
