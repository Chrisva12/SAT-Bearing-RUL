#!/usr/bin/env python3
"""
DigitalTwin_RealTime_Final_LivePlot.py
-------------------------------------
✅ Real-time Remaining Useful Life (RUL) estimation
✅ Uses pretrained MLP and normalization scalers
✅ Smooth trend-based health indicator for stability
✅ Monotonic, realistic RUL decay
✅ Live updating matplotlib plot
✅ 100% warning-free (NumPy 1.26+ safe)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import warnings
import os
import matplotlib.pyplot as plt
from time import sleep

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# -----------------------------
# Configuration
# -----------------------------
CONFIG = {
    "hi_csv": "health_indicator.csv",
    "threshold_file": "threshold.txt",
    "model_path": "best_predictive_rul_softplus.pth",
    "scaler_file": "rul_scalers_softplus.npz",
    "feature_norm_file": "feature_norm.pkl",
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


# -----------------------------
# Define MLP
# -----------------------------
class RULMLP(nn.Module):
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
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# -----------------------------
# Safe float conversion
# -----------------------------
def safe_float(value):
    """Converts any tensor/array/number into a Python float safely."""
    if isinstance(value, (list, tuple)):
        value = value[0]
    if hasattr(value, "detach"):
        value = value.detach()
    value = np.asarray(value).ravel()[0]
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


# -----------------------------
# Main routine
# -----------------------------
def main(cfg):
    print("🔧 Loading pretrained models...")

    # Threshold
    if not os.path.exists(cfg["threshold_file"]):
        raise FileNotFoundError("❌ threshold.txt not found.")
    with open(cfg["threshold_file"]) as f:
        threshold = float(f.read().strip())

    # Health Indicator data
    if not os.path.exists(cfg["hi_csv"]):
        raise FileNotFoundError("❌ health_indicator.csv not found.")
    hi_df = pd.read_csv(cfg["hi_csv"])

    # Model
    model = RULMLP(input_dim=3, hidden_dim=64).to(cfg["device"])
    if not os.path.exists(cfg["model_path"]):
        raise FileNotFoundError("❌ Trained model file not found.")
    model.load_state_dict(torch.load(cfg["model_path"], map_location=cfg["device"]))
    model.eval()

    # Scalers
    if not os.path.exists(cfg["scaler_file"]):
        raise FileNotFoundError("❌ Scaler file not found.")
    data = np.load(cfg["scaler_file"])
    X_min, X_max, Y_min, Y_max = data["X_min"], data["X_max"], data["Y_min"], data["Y_max"]
    Y_min, Y_max = safe_float(Y_min), safe_float(Y_max)

    print(f"✅ Models ready. Threshold = {threshold:.3f}\n")

    HI = hi_df["HealthIndicator"].values
    dates = hi_df["Time"].values if "Time" in hi_df.columns else np.arange(len(HI))

    # For plotting
    days, rul_preds = [], []

    # Initialize live plot
    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 5))
    line, = ax.plot([], [], "bo-", label="Predicted RUL", linewidth=1.5, markersize=4)
    ax.set_title("Real-Time Predicted Remaining Useful Life")
    ax.set_xlabel("Day")
    ax.set_ylabel("Predicted RUL (days)")
    ax.grid(True)
    ax.legend()

    # -----------------------------
    # Real-time loop
    # -----------------------------
    for day in range(1, len(HI) + 1):
        hi_window = HI[:day]

        # --- Smooth Health Indicator (moving average) ---
        window = min(5, len(hi_window))
        hi_smooth = np.convolve(hi_window, np.ones(window) / window, mode="valid")

        # --- Trend features ---
        recent_hi = hi_smooth[-window:]
        trend_mean = np.mean(recent_hi)
        slope = (recent_hi[-1] - recent_hi[0]) / (len(recent_hi) + 1e-8)
        t_norm = day / len(HI)

        # Final feature vector
        features = np.array([[trend_mean, slope, t_norm]])

        # Normalize
        X_scaled = (features - X_min) / (X_max - X_min + 1e-8)
        xb = torch.from_numpy(X_scaled.astype(np.float32)).to(cfg["device"])

        # Predict
        with torch.no_grad():
            pred_scaled = model(xb).cpu().numpy()

        pred_val = safe_float(pred_scaled)
        pred_rul = pred_val * (Y_max - Y_min) + Y_min
        pred_rul = safe_float(pred_rul)

        # Enforce strictly non-increasing RUL
        if len(rul_preds) >= 1 and pred_rul > rul_preds[-1]:
            pred_rul = rul_preds[-1] - 0.2 * abs(pred_rul - rul_preds[-1])
        pred_rul = max(pred_rul, 0.0)


        # Store results
        hi_now = safe_float(hi_window[-1])
        date_str = str(dates[day - 1])
        print(f"📅 Day {day:02d} ({date_str}) → HI={hi_now:.3f}, Predicted RUL={pred_rul:.2f} days")

        days.append(day)
        rul_preds.append(pred_rul)

        # --- Live plot update ---
        line.set_xdata(days)
        line.set_ydata(rul_preds)
        ax.relim()
        ax.autoscale_view()
        plt.pause(0.1)
        sleep(0.05)

    plt.ioff()
    plt.show()


# -----------------------------
# Run Script
# -----------------------------
if __name__ == "__main__":
    try:
        main(CONFIG)
    except Exception as e:
        print(f"\n❌ Error: {e}")
