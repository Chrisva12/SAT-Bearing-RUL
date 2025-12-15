#!/usr/bin/env python3
"""
Improved MLP for RUL Prediction (Final Version)
-----------------------------------------------
✔ Normalizes inputs & target
✔ Adds dropout + AdamW + LR scheduler
✔ Plots loss curves
✔ Saves results to CSV
✔ Wider output scaling (no underestimation)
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
# MLP Model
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
            nn.Sigmoid()  # Force output in (0,1) range for stable scaling
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# -----------------------------
# Main
# -----------------------------
def main(cfg):
    # Load data
    hi_df = pd.read_csv(cfg["health_csv"])
    with open(cfg["threshold_file"]) as f:
        threshold = float(f.read().strip())

    HI = hi_df["HealthIndicator"].values.astype(np.float32)
    time = hi_df["Time"].values.astype(np.float32)

    # -----------------------------
    # Compute True RUL
    # -----------------------------
    #fail_idx = np.where(HI >= threshold)[0]
    fail_point = len(HI) - 1
    RUL = (fail_point - np.arange(len(HI))).astype(np.float32)

    # -----------------------------
    # Compute features: Inverted HI, dHI, normalized time
    # -----------------------------
    HI_norm = 1 - ((HI - HI.min()) / (HI.max() - HI.min()))
    dHI = np.gradient(HI_norm)
    t_norm = np.arange(len(HI_norm)) / len(HI_norm)
    features = np.stack([HI_norm, dHI, t_norm], axis=1)

    print(f"Feature matrix shape: {features.shape} (columns = [HI, dHI, time])")

    # -----------------------------
    # Normalize features & target
    # -----------------------------
    X_scaler = MinMaxScaler()
    Y_scaler = MinMaxScaler()

    X_scaled = X_scaler.fit_transform(features)
    Y_scaled = Y_scaler.fit_transform(RUL.reshape(-1, 1)).flatten()

    # -----------------------------
    # Split train/validation
    # -----------------------------
    split = int(0.8 * len(features))
    X_train, X_val = X_scaled[:split], X_scaled[split:]
    Y_train, Y_val = Y_scaled[:split], Y_scaled[split:]

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train).float(),
                                            torch.from_numpy(Y_train).float()),
                              batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val).float(),
                                          torch.from_numpy(Y_val).float()),
                            batch_size=cfg["batch_size"], shuffle=False)

    # -----------------------------
    # Model setup
    # -----------------------------
    model = RULMLP(input_dim=features.shape[1], hidden_dim=cfg["hidden_dim"]).to(cfg["device"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=200, gamma=0.8)
    mse = nn.MSELoss()

    best_val = float('inf')
    train_losses, val_losses = [], []

    # -----------------------------
    # Training loop
    # -----------------------------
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
                loss = mse(pred, yb)
                total_val += loss.item() * xb.size(0)

        avg_train = total_train / len(train_loader.dataset)
        avg_val = total_val / len(val_loader.dataset)
        train_losses.append(avg_train)
        val_losses.append(avg_val)

        if (ep + 1) % 100 == 0:
            print(f"Epoch {ep+1}/{cfg['epochs']} | Train {avg_train:.4f} | Val {avg_val:.4f}")

        if avg_val < best_val:
            best_val = avg_val
            torch.save(model.state_dict(), "best_rul_mlp.pth")

    # -----------------------------
    # Evaluation
    # -----------------------------
    model.load_state_dict(torch.load("best_rul_mlp.pth"))
    model.eval()
    with torch.no_grad():
        preds_scaled = model(torch.from_numpy(X_scaled).float().to(cfg["device"])).cpu().numpy()
        preds = Y_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()

    # -----------------------------
    # Plot Results
    # -----------------------------
    plt.figure(figsize=(10, 5))
    plt.plot(time, RUL, label="True RUL", linewidth=2)
    plt.plot(time, preds, "--", label="Predicted RUL (MLP, normalized)", linewidth=2)
    plt.xlabel("Time index")
    plt.ylabel("RUL (time units)")
    plt.title("Final MLP RUL Prediction (Normalized & Regularized)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # -----------------------------
    # Plot Loss Curves
    # -----------------------------
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # -----------------------------
    # Save predictions
    # -----------------------------
    result_df = pd.DataFrame({
        "Time": time,
        "True_RUL": RUL,
        "Predicted_RUL": preds
    })
    result_df.to_csv("rul_predictions.csv", index=False)
    print("✅ Results saved to rul_predictions.csv")
    print(f"✅ Final Predicted RUL: {preds[-1]:.2f} | True: {RUL[-1]:.2f}")


if __name__ == "__main__":
    main(CONFIG)
