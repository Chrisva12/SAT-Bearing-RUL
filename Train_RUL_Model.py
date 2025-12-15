#!/usr/bin/env python3
"""
Train Robust RUL Predictor with Partial-Life Augmentation
---------------------------------------------------------
✅ Uses health_indicator.csv & threshold.txt from Health_Indicator.py
✅ Builds augmented dataset (partial-life truncations)
✅ Trains MLP with dropout + AdamW optimizer
✅ Saves model + scalers for Partial_rul.py inference
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
import random
import warnings
import os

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
            nn.Sigmoid(),  # Normalized output (0–1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# -----------------------------
# Utility: Build Dataset with Partial-Life Augmentation
# -----------------------------
def build_dataset(hi_df, threshold):
    HI = hi_df["HealthIndicator"].values.astype(np.float32)
    time = hi_df["Time"].values.astype(np.float32)

    fail_idx = np.where(HI >= threshold)[0]
    fail_point = fail_idx[0] if len(fail_idx) else len(HI) - 1
    RUL = (fail_point - np.arange(len(HI))).astype(np.float32)

    HI_norm = 1 - ((HI - HI.min()) / (HI.max() - HI.min()))
    dHI = np.gradient(HI_norm)
    t_norm = np.arange(len(HI_norm)) / len(HI_norm)

    X = np.stack([HI_norm, dHI, t_norm], axis=1)
    return X, RUL, time


def build_augmented_dataset(X_full, Y_full, augment_factor=8):
    """Create multiple truncated versions of degradation sequences"""
    X_aug, Y_aug = [], []
    n = len(X_full)
    for _ in range(augment_factor):
        cutoff = np.random.randint(int(0.3 * n), n)  # 30–100% of life
        for i in range(cutoff):
            X_aug.append(X_full[i])
            Y_aug.append(Y_full[i])
    return np.array(X_aug), np.array(Y_aug)


# -----------------------------
# Training Routine
# -----------------------------
def train_rul_model(cfg):
    hi_df = pd.read_csv(cfg["health_csv"])
    with open(cfg["threshold_file"]) as f:
        threshold = float(f.read().strip())

    # Build full dataset
    X, Y, time = build_dataset(hi_df, threshold)
    print(f"📊 Full dataset loaded: {len(X)} samples | Features: {X.shape[1]}")

    # Normalize
    X_scaler = MinMaxScaler()
    Y_scaler = MinMaxScaler()
    X_scaled = X_scaler.fit_transform(X)
    Y_scaled = Y_scaler.fit_transform(Y.reshape(-1, 1)).flatten()

    # Save scalers for inference
    np.savez("rul_scalers_50d.npz",
             X_min=X_scaler.data_min_, X_max=X_scaler.data_max_,
             Y_min=Y_scaler.data_min_, Y_max=Y_scaler.data_max_)
    print("✅ Saved normalization scalers (rul_scalers_50d.npz)")

    # Augment partial-life samples
    X_aug, Y_aug = build_augmented_dataset(X_scaled, Y_scaled, augment_factor=8)
    split = int(0.8 * len(X_aug))
    X_train, X_val = X_aug[:split], X_aug[split:]
    Y_train, Y_val = Y_aug[:split], Y_aug[split:]
    print(f"📈 Augmented dataset: {len(X_aug)} samples (train {len(X_train)}, val {len(X_val)})")

    # PyTorch data loaders
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train).float(),
                                            torch.from_numpy(Y_train).float()),
                              batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val).float(),
                                          torch.from_numpy(Y_val).float()),
                            batch_size=cfg["batch_size"], shuffle=False)

    # Model setup
    model = RULMLP(input_dim=X.shape[1], hidden_dim=cfg["hidden_dim"]).to(cfg["device"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=200, gamma=0.8)
    mse = nn.MSELoss()

    best_val = float("inf")
    train_losses, val_losses = [], []

    # Training loop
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

        # Validation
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

    # Plot losses
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("RUL MLP Training (Augmented)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    print(f"✅ Model training completed. Best val loss: {best_val:.4f}")
    print("✅ Model saved as best_predictive_rul_50d.pth")

    return model, X_scaler, Y_scaler


# -----------------------------
# Evaluation Visualization
# -----------------------------
def visualize_predictions(model, X_scaled, Y_scaled, Y_scaler, cfg):
    model.eval()
    with torch.no_grad():
        preds_scaled = model(torch.from_numpy(X_scaled).float().to(cfg["device"])).cpu().numpy()
    preds = Y_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    Y_true = Y_scaler.inverse_transform(Y_scaled.reshape(-1, 1)).flatten()

    plt.figure(figsize=(10, 5))
    plt.plot(Y_true, label="True RUL", lw=2)
    plt.plot(preds, "--", label="Predicted RUL", lw=2)
    plt.title("Predicted vs True RUL (Full Life)")
    plt.xlabel("Sample index")
    plt.ylabel("Remaining Useful Life")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    model, X_scaler, Y_scaler = train_rul_model(CONFIG)

    # Optional: visualize full-run predictions
    hi_df = pd.read_csv(CONFIG["health_csv"])
    with open(CONFIG["threshold_file"]) as f:
        threshold = float(f.read().strip())
    X, Y, _ = build_dataset(hi_df, threshold)
    X_scaled = X_scaler.transform(X)
    Y_scaled = Y_scaler.transform(Y.reshape(-1, 1)).flatten()

    visualize_predictions(model, X_scaled, Y_scaled, Y_scaler, CONFIG)
