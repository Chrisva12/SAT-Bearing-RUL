import os
import numpy as np
import pandas as pd
import joblib
from scipy.stats import skew, kurtosis
import matplotlib.pyplot as plt

# =========================================================
# CONFIGURATION (EDIT PATHS ONLY IF NEEDED)
# =========================================================
BASE_DIR = r"C:\Users\chris\Desktop\Projects\SAT"
IMS_DIR = os.path.join(BASE_DIR, "3rd_test", "txt")
MODEL_DIR = os.path.join(BASE_DIR, "Models_IMS_Set3_B3")
OUT_DIR = os.path.join(BASE_DIR, "HI_Others")

os.makedirs(OUT_DIR, exist_ok=True)

# =========================================================
# AUTOENCODER CLASS (MUST MATCH TRAINING)
# =========================================================
class Autoencoder:
    def __init__(self, input_dim, hidden=8, lr=0.001):
        np.random.seed(42)
        self.W1 = np.random.randn(input_dim, hidden) * 0.1
        self.b1 = np.zeros(hidden)
        self.W2 = np.random.randn(hidden, input_dim) * 0.1
        self.b2 = np.zeros(input_dim)
        self.lr = lr

    def relu(self, x):
        return np.maximum(0, x)

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = self.relu(z1)
        out = a1 @ self.W2 + self.b2
        return out

    def reconstruct(self, X):
        return self.forward(X)

    def reconstruction_error(self, X):
        out = self.forward(X)
        return np.mean((X - out) ** 2, axis=1)

# =========================================================
# LOAD TRAINED MODELS
# =========================================================
ae = joblib.load(os.path.join(MODEL_DIR, "autoencoder.pkl"))
norm = joblib.load(os.path.join(MODEL_DIR, "feature_norm.pkl"))

mean = norm["mean"]
std = norm["std"].replace(0, 1e-8)

# MUST MATCH TRAINING FEATURES (ORDER MATTERS)
SELECTED_FEATURES = [
    "Skewness",
    "Kurtosis",
    "CrestFactor",
    "ShapeFactor",
    "ImpulseFactor"
]

# =========================================================
# FEATURE FUNCTIONS
# =========================================================
def rms(x):
    return np.sqrt(np.mean(x**2))

def crest_factor(x):
    return np.max(np.abs(x)) / (rms(x) + 1e-8)

def shape_factor(x):
    return rms(x) / (np.mean(np.abs(x)) + 1e-8)

def impulse_factor(x):
    return np.max(np.abs(x)) / (np.mean(np.abs(x)) + 1e-8)

def extract_features(signal):
    return {
        "Skewness": skew(signal),
        "Kurtosis": kurtosis(signal),
        "CrestFactor": crest_factor(signal),
        "ShapeFactor": shape_factor(signal),
        "ImpulseFactor": impulse_factor(signal),
    }

# =========================================================
# HI GENERATION FUNCTION
# =========================================================
def generate_hi_for_bearing(bearing_id, channel_idx):

    print(f"\nProcessing Bearing {bearing_id}")

    # IMS files have NO extension
    files = sorted([
        f for f in os.listdir(IMS_DIR)
        if os.path.isfile(os.path.join(IMS_DIR, f))
    ])

    print(f"Found {len(files)} files for Bearing {bearing_id}")

    HI = []

    for i, fname in enumerate(files):
        path = os.path.join(IMS_DIR, fname)
        raw = np.loadtxt(path)

        sig = raw[:, channel_idx]

        feats = extract_features(sig)
        x = np.array([feats[k] for k in SELECTED_FEATURES], dtype=float).reshape(1, -1)

        # Normalize using training stats
        x_norm = (x - mean.values) / std.values
        x_norm = np.nan_to_num(x_norm)

        err = ae.reconstruction_error(x_norm)[0]
        HI.append(err)

        if i % 500 == 0:
            print(f"B{bearing_id} | t={i} | HI={err:.6e}")

    HI = np.array(HI)

    # Safety check
    if HI.size == 0:
        raise RuntimeError(f"No HI values computed for Bearing {bearing_id}")

    # Normalize HI for visualization
    HI_norm = (HI - HI.min()) / (HI.max() - HI.min() + 1e-8)

    df = pd.DataFrame({"HI": HI_norm})
    out_file = os.path.join(OUT_DIR, f"HI_B{bearing_id}.csv")
    df.to_csv(out_file, index=False)


    print(f"Saved: {out_file}")

    # Plot
    plt.figure(figsize=(9, 4))
    plt.plot(HI_norm, linewidth=2)
    plt.title(f"Health Indicator – Bearing {bearing_id}")
    plt.xlabel("Time Index")
    plt.ylabel("HI")
    plt.grid(True)
    plt.tight_layout()

    plot_file = os.path.join(OUT_DIR, f"HI_B{bearing_id}.png")
    plt.savefig(plot_file, dpi=300)
    plt.show()
    plt.close()

    print(f"Saved plot: {plot_file}")


# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":

    # IMS Set-3 channel mapping
    # B1 → 0, B2 → 1, B3 → 2, B4 → 3
    generate_hi_for_bearing(bearing_id=1, channel_idx=0)
    generate_hi_for_bearing(bearing_id=2, channel_idx=1)
    generate_hi_for_bearing(bearing_id=4, channel_idx=3)

    print("\n✅ HI generation for other bearings completed successfully.")
