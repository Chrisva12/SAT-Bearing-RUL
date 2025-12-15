#!/usr/bin/env python3
"""
MLP-based RUL Prediction for IMS Dataset
(Structure identical to original MLP_RUL.py)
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
# Config (IMS)
# -----------------------------
CONFIG = {
    "hi_csv": r"C:\Users\chris\Desktop\Projects\SAT\HI_Others\HI_B4.csv",
    "hidden_dim": 64,
    "epochs": 800,
    "batch_size": 8,
    "lr": 1e-4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}


# -----------------------------
# MLP Model (UNCHANGED)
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
# Main
# -----------------------------
def main(cfg):

    # -----------------------------
    # Load IMS HI
    # -----------------------------
    hi_df = pd.read_csv(cfg["hi_csv"])
    HI = hi_df["HI"].values.astype(np.float32)

    N = len(HI)
    time = np.arange(N).astype(np.float32)

    # -----------------------------
    # True RUL (IMS definition)
    # -----------------------------
    RUL = (N - 1 - time).astype(np.float32)

    # -----------------------------
    # Features (SAME AS BEFORE)
    # -----------------------------
    HI_norm = 1 - ((HI - HI.min()) / (HI.max() - HI.min() + 1e-8))
    dHI = np.gradient(HI_norm)
    t_norm = time / time.max()

    features = np.stack([HI_norm, dHI, t_norm], axis=1)

    print(f"Feature matrix shape: {features.shape} (HI, dHI, time)")

    # -----------------------------
    # Normalize features & target
    # -----------------------------
    X_scaler = MinMaxScaler()
    Y_scaler = MinMaxScaler()

    X_scaled = X_scaler.fit_transform(features)
    Y_scaled = Y_scaler.fit_transform(RUL.reshape(-1, 1)).flatten()

    # -----------------------------
    # Train / Validation split
    # -----------------------------
    split = int(0.8 * N)

    X_train, X_val = X_scaled[:split], X_scaled[split:]
    Y_train, Y_val = Y_scaled[:split], Y_scaled[split:]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train).float(),
                      torch.from_numpy(Y_train).float()),
        batch_size=cfg["batch_size"], shuffle=True)

    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val).float(),
                      torch.from_numpy(Y_val).float()),
        batch_size=cfg["batch_size"], shuffle=False)

    # -----------------------------
    # Model setup
    # -----------------------------
    model = RULMLP(input_dim=3, hidden_dim=cfg["hidden_dim"]).to(cfg["device"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=200, gamma=0.8)
    mse = nn.MSELoss()

    best_val = float("inf")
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

        if (ep + 1) % 100 == 0:
            print(f"Epoch {ep+1}/{cfg['epochs']} | Train {avg_train:.4f} | Val {avg_val:.4f}")

        if avg_val < best_val:
            best_val = avg_val
            torch.save(model.state_dict(), "best_rul_mlp_ims.pth")

    # -----------------------------
    # Evaluation
    # -----------------------------
    model.load_state_dict(torch.load("best_rul_mlp_ims.pth"))
    model.eval()

    with torch.no_grad():
        preds_scaled = model(torch.from_numpy(X_scaled).float().to(cfg["device"])).cpu().numpy()
        preds = Y_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()

    # -----------------------------
    # Plot RUL
    # -----------------------------
    plt.figure(figsize=(10, 5))
    plt.plot(time, RUL, label="True RUL", linewidth=2)
    plt.plot(time, preds, "--", label="Predicted RUL (MLP)", linewidth=2)
    plt.xlabel("Time index")
    plt.ylabel("RUL")
    plt.title("IMS RUL Prediction using HI-based MLP")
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
    # Save results
    # -----------------------------
    out = pd.DataFrame({
        "Time": time,
        "True_RUL": RUL,
        "Predicted_RUL": preds
    })
    out.to_csv("rul_predictions_ims.csv", index=False)

    print("✅ IMS RUL prediction completed")
    print(f"Final predicted RUL: {preds[-1]:.2f} | True: {RUL[-1]:.2f}")

# -----------------------------
if __name__ == "__main__":
    main(CONFIG)
