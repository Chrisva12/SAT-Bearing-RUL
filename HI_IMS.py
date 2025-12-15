import os
import numpy as np
import pandas as pd
from scipy.signal import hilbert
import joblib
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
IMS_DIR = r"C:/Users/chris/Desktop/Projects/SAT/3rd_test/txt/"
BEARING_CHANNEL = 2          # Bearing 3 in 3rd_test
HEALTHY_RATIO = 0.30         # first 30% only
MODEL_DIR = "./Models_HealthyAE/"
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------- AUTOENCODER ----------------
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
        self.out = self.a1 @ self.W2 + self.b2
        return self.out

    def fit(self, X, epochs=400):
        for _ in range(epochs):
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

    def reconstruction_error(self, X):
        out = self.forward(X)
        return np.mean((X - out) ** 2, axis=1)

# ---------------- FEATURES ----------------
def rms(x):
    return np.sqrt(np.mean(x**2))

def extract_features(x):
    return {
        "RMS": rms(x),
        "Kurtosis": pd.Series(x).kurt(),
        "Skewness": pd.Series(x).skew(),
        "CrestFactor": np.max(np.abs(x)) / (rms(x)+1e-12),
        "ImpulseFactor": np.max(np.abs(x)) / (np.mean(np.abs(x))+1e-12)
    }

# ---------------- LOAD DATA ----------------
files = sorted([
    f for f in os.listdir(IMS_DIR)
    if os.path.isfile(os.path.join(IMS_DIR, f))
])

rows = []
for f in files:
    raw = np.loadtxt(os.path.join(IMS_DIR, f))
    sig = raw[:, BEARING_CHANNEL]
    env = np.abs(hilbert(sig))
    rows.append(extract_features(env))

df = pd.DataFrame(rows)

# ---------------- HEALTHY ONLY ----------------
N = len(df)
healthy_N = int(HEALTHY_RATIO * N)
healthy_df = df.iloc[:healthy_N]

mean = healthy_df.mean()
std = healthy_df.std().replace(0, 1e-8)

X_healthy = ((healthy_df - mean) / std).values

# ---------------- TRAIN AE ----------------
ae = Autoencoder(X_healthy.shape[1])
ae.fit(X_healthy)

joblib.dump(ae, MODEL_DIR + "autoencoder.pkl")
joblib.dump({"mean": mean, "std": std}, MODEL_DIR + "feature_norm.pkl")

print("✅ Healthy-only autoencoder trained and saved")

# =========================================================
# 🔽 ADDITION: COMPUTE & PLOT HI FOR FULL BEARING-3 LIFE
# =========================================================

X_full = ((df - mean) / std).values
X_full = np.nan_to_num(X_full)

HI = ae.reconstruction_error(X_full)

# normalize only for visualization
HI_norm = (HI - HI.min()) / (HI.max() - HI.min() + 1e-12)

df_hi = pd.DataFrame({
    "Index": np.arange(len(HI_norm)),
    "HI": HI_norm
})

df_hi.to_csv(MODEL_DIR + "HI_B3.csv", index=False)

# ---------------- PLOT ----------------
plt.figure(figsize=(10, 4))
plt.plot(df_hi["Index"], df_hi["HI"], label="HI (Bearing 3)")
plt.axvline(healthy_N, color="r", linestyle="--", label="End of healthy region")
plt.xlabel("Time index")
plt.ylabel("Health Indicator")
plt.title("Bearing 3 Health Indicator (Healthy-only AE)")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(MODEL_DIR + "HI_B3.png")
plt.show()
