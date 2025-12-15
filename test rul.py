#!/usr/bin/env python3
"""
Real-Time Predictive RUL Estimation (50-Day Dataset)
----------------------------------------------------
✅ Trains MLP using partial-life samples (Strategy 1)
✅ Predicts RUL even when only first few days of data are available
✅ Simulates real-time monitoring for a 50-day life
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
import random, warnings

warnings.filterwarnings("ignore", category=UserWarning)

# -----------------------------
# Reproducibility
# -----------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# -----------------------------
# Config
# -----------------------------
CONFIG = {
    "health_csv": "health_indicator.csv",
    "threshold_file": "threshold.txt",
    "hidden_dim": 64,
    "epochs": 800,
    "batch_size": 8,
    "lr": 1e-4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# -----------------------------
# Model Definition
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
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# -----------------------------
# Dataset Builder (Partial-Life)
# -----------------------------
def build_partial_dataset(hi_df, threshold):
    HI = hi_df["HealthIndicator"].values.astype(np.float32)
    time = hi_df["Time"].values.astype(np.float32)
    fail_idx = np.where(HI >= threshold)[0]
    fail_point = fail_idx[0] if len(fail_idx) else len(HI) - 1
    RUL = (fail_point - np.arange(len(HI))).astype(np.float32)

    HI_norm = 1 - ((HI - HI.min()) / (HI.max() - HI.min()))
    dHI = np.gradient(HI_norm)
    t_norm = np.arange(len(HI_norm)) / len(HI_norm)

    X = np.stack([HI_norm, dHI, t_norm], axis=1)
    return X, RUL, time, fail_point


# -----------------------------
# Training Routine
# -----------------------------
def train_predictive_mlp(cfg):
    hi_df = pd.read_csv(cfg["health_csv"])
    with open(cfg["threshold_file"]) as f:
        threshold = float(f.read().strip())

    X, Y, time, fail_point = build_partial_dataset(hi_df, threshold)
    print(f"Dataset: {len(X)} days | Failure at day {fail_point}")

    X_scaler = MinMaxScaler()
    Y_scaler = MinMaxScaler()
    X_scaled = X_scaler.fit_transform(X)
    Y_scaled = Y_scaler.fit_transform(Y.reshape(-1, 1)).flatten()

    split = int(0.8 * len(X))
    X_train, X_val = X_scaled[:split], X_scaled[split:]
    Y_train, Y_val = Y_scaled[:split], Y_scaled[split:]

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train).float(),
                                            torch.from_numpy(Y_train).float()),
                              batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val).float(),
                                          torch.from_numpy(Y_val).float()),
                            batch_size=cfg["batch_size"], shuffle=False)

    model = RULMLP(input_dim=X.shape[1], hidden_dim=cfg["hidden_dim"]).to(cfg["device"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=200, gamma=0.8)
    mse = nn.MSELoss()

    best_val = float("inf")
    train_losses, val_losses = [], []

    for ep in range(cfg["epochs"]):
        model.train()
        total_train = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(cfg["device"]), yb.to(cfg["device"])
            opt.zero_grad()
            pred = model(xb)
            loss = mse(pred, yb)
            loss.backward()
            opt.step()
            total_train += loss.item() * xb.size(0)
        scheduler.step()

        model.eval()
        total_val = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(cfg["device"]), yb.to(cfg["device"])
                pred = model(xb)
                total_val += mse(pred, yb).item() * xb.size(0)

        avg_train = total_train / len(train_loader.dataset)
        avg_val = total_val / len(val_loader.dataset)
        train_losses.append(avg_train)
        val_losses.append(avg_val)

        if avg_val < best_val:
            best_val = avg_val
            torch.save(model.state_dict(), "best_predictive_rul_50d.pth")

        if (ep + 1) % 100 == 0:
            print(f"Epoch {ep+1}/{cfg['epochs']} | Train {avg_train:.4f} | Val {avg_val:.4f}")

    model.load_state_dict(torch.load("best_predictive_rul_50d.pth"))
    model.eval()

    with torch.no_grad():
        preds_scaled = model(torch.from_numpy(X_scaled).float().to(cfg["device"])).cpu().numpy()
        preds = Y_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()

    # Plot RUL curve
    plt.figure(figsize=(10, 5))
    plt.plot(time, Y, label="True RUL", linewidth=2)
    plt.plot(time, preds, "--", label="Predicted RUL (trained on all points)", linewidth=2)
    plt.xlabel("Day")
    plt.ylabel("Remaining Useful Life")
    plt.title("RUL Prediction (50-Day Life)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Save scalers and model info
    torch.save(model.state_dict(), "best_predictive_rul_50d.pth")
    np.savez("rul_scalers_50d.npz", X_min=X_scaler.data_min_, X_max=X_scaler.data_max_,
             Y_min=Y_scaler.data_min_, Y_max=Y_scaler.data_max_)

    print("✅ Model trained and saved successfully!")
    return model, X_scaler, Y_scaler, hi_df, threshold, fail_point


# -----------------------------
# Real-Time Prediction Function
# -----------------------------
def predict_realtime_rul(days_of_data, model, X_scaler, Y_scaler, hi_df, threshold, cfg):
    X_full, Y_full, time, fail_point = build_partial_dataset(hi_df, threshold)

    # Partial data (simulate only first N days)
    partial_HI = hi_df.iloc[:days_of_data]
    HI = partial_HI["HealthIndicator"].values.astype(np.float32)
    HI_norm = 1 - ((HI - hi_df["HealthIndicator"].min()) /
                   (hi_df["HealthIndicator"].max() - hi_df["HealthIndicator"].min()))
    dHI = np.gradient(HI_norm)
    t_norm = np.arange(len(HI_norm)) / len(X_full)

    latest_sample = np.array([[HI_norm[-1], dHI[-1], t_norm[-1]]])
    latest_scaled = (latest_sample - X_scaler.data_min_) / (X_scaler.data_max_ - X_scaler.data_min_ + 1e-12)

    model.eval()
    with torch.no_grad():
        pred_scaled = model(torch.from_numpy(latest_scaled).float().to(cfg["device"]))
    pred_rul = pred_scaled.cpu().numpy().flatten()[0]
    pred_rul = pred_rul * (Y_scaler.data_max_ - Y_scaler.data_min_) + Y_scaler.data_min_

    pred_rul_value = float(np.squeeze(pred_rul))
    print(f"📅 After {days_of_data} days → Predicted RUL: {pred_rul_value:.2f} days remaining")
    return pred_rul_value


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    model, X_scaler, Y_scaler, hi_df, threshold, fail_point = train_predictive_mlp(CONFIG)

    print("\n🧠 Simulating Real-Time RUL Estimation:\n")
    for days in [10, 20, 30, 40, 45]:
        predict_realtime_rul(days, model, X_scaler, Y_scaler, hi_df, threshold, CONFIG)
