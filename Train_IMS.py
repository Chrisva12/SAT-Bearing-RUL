import os
import numpy as np
import pandas as pd
import joblib
from scipy.stats import skew, kurtosis
import matplotlib.pyplot as plt

# =========================================================
# PATHS
# =========================================================
BASE_DIR = r"C:\Users\chris\Desktop\Projects\SAT"
IMS_DIR = os.path.join(BASE_DIR, "3rd_test", "txt")
MODEL_DIR = os.path.join(BASE_DIR, "Models_IMS_Set3_B3")

os.makedirs(MODEL_DIR, exist_ok=True)

# =========================================================
# CONFIG
# =========================================================
BEARING3_CHANNEL = 2          # IMS Set-3 → Bearing-3
HEALTHY_SAMPLES = 600         # healthy-only portion
HIDDEN_NEURONS = 8
EPOCHS = 3000
LR = 0.001

# =========================================================
# SELECTED FEATURES (LOCKED)
# =========================================================
SELECTED_FEATURES = [
    "Skewness",
    "Kurtosis",
    "CrestFactor",
    "ShapeFactor",
    "ImpulseFactor"
]

# =========================================================
# AUTOENCODER CLASS (MUST NEVER CHANGE)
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
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.relu(self.z1)
        out = self.a1 @ self.W2 + self.b2
        return out

    def reconstruct(self, X):
        return self.forward(X)

    def fit(self, X, epochs=1000):
        for ep in range(epochs):
            out = self.forward(X)
            err = out - X

            dW2 = self.a1.T @ err / len(X)
            db2 = err.mean(axis=0)

            da1 = err @ self.W2.T
            dz1 = da1 * (self.z1 > 0)

            dW1 = X.T @ dz1 / len(X)
            db1 = dz1.mean(axis=0)

            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1

            if ep % 500 == 0:
                loss = np.mean(err**2)
                print(f"Epoch {ep}/{epochs} | Loss {loss:.6e}")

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

def extract_features(sig):
    return {
        "Skewness": skew(sig),
        "Kurtosis": kurtosis(sig),
        "CrestFactor": crest_factor(sig),
        "ShapeFactor": shape_factor(sig),
        "ImpulseFactor": impulse_factor(sig)
    }

# =========================================================
# LOAD IMS FILES (NO EXTENSION ASSUMPTION)
# =========================================================
files = sorted([
    f for f in os.listdir(IMS_DIR)
    if os.path.isfile(os.path.join(IMS_DIR, f))
])

print(f"Found {len(files)} IMS files")

# =========================================================
# EXTRACT FEATURES FOR BEARING-3
# =========================================================
rows = []

for i, fname in enumerate(files[:HEALTHY_SAMPLES]):
    raw = np.loadtxt(os.path.join(IMS_DIR, fname))
    sig = raw[:, BEARING3_CHANNEL]

    feats = extract_features(sig)
    feats["Index"] = i
    rows.append(feats)

df = pd.DataFrame(rows)
df.set_index("Index", inplace=True)

print("Extracted healthy feature matrix:", df.shape)

# =========================================================
# NORMALIZATION (SAVED)
# =========================================================
mean = df[SELECTED_FEATURES].mean()
std = df[SELECTED_FEATURES].std().replace(0, 1e-8)

X = (df[SELECTED_FEATURES] - mean) / std
X = X.values.astype(float)

# =========================================================
# TRAIN AUTOENCODER
# =========================================================
ae = Autoencoder(
    input_dim=len(SELECTED_FEATURES),
    hidden=HIDDEN_NEURONS,
    lr=LR
)

print("Training autoencoder...")
ae.fit(X, epochs=EPOCHS)

# =========================================================
# SAVE MODELS
# =========================================================
joblib.dump(ae, os.path.join(MODEL_DIR, "autoencoder.pkl"))
joblib.dump({"mean": mean, "std": std}, os.path.join(MODEL_DIR, "feature_norm.pkl"))

print("✅ Healthy-only autoencoder trained and saved")

# =========================================================
# VERIFY DIMENSIONS (CRITICAL)
# =========================================================
print("AE W1 shape:", ae.W1.shape)   # MUST be (5, hidden)
