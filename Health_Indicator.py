import os
import numpy as np
import pandas as pd
from scipy.io import loadmat
from datetime import datetime
from scipy.stats import skew, kurtosis
from scipy.signal import stft, get_window, hilbert
import matplotlib.pyplot as plt
import warnings

# Suppress warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)

def parse_date_from_filename(filename):
    """Extract datetime from filename formatted as 'data-YYYYMMDDTHHMMSSZ.mat'."""
    date_str = filename.split('-')[1].split('.')[0]  # Extract date part
    return datetime.strptime(date_str, '%Y%m%dT%H%M%SZ')

def pkurtosis(x, fs=None, window=128):
    """Compute spectral kurtosis using STFT."""
    x = np.asarray(x)
    nperseg = window
    noverlap = int(0.8 * nperseg)
    nfft = 8 * nperseg
    win = get_window('hamming', nperseg)
    
    # Compute STFT and power spectral density
    f, t, Zxx = stft(x, fs=fs, window=win, nperseg=nperseg,
                     noverlap=noverlap, nfft=nfft, return_onesided=True)
    win_power = np.sum(win**2)
    P = np.abs(Zxx)**2 / win_power  # Power spectral density
    
    K = P.shape[1]
    if K < 4:
        return np.zeros(10), np.linspace(0, fs/2, 10)  # Return dummy values
    
    # Compute moments for spectral kurtosis
    M2 = np.mean(P, axis=1)**2
    M4 = np.mean(P**2, axis=1)
    SK = (K * (K + 1) / ((K - 1) * (K - 2))) * (M4 / M2) - (3 * (K - 1)**2 / ((K - 2) * (K - 3)))
    
    # Apply frequency mask if sampling rate provided
    if fs is not None:
        freq_res = fs / nfft
        cutoff = 8 * freq_res
        mask = (f > cutoff) & (f < (fs/2 - cutoff))
        SK[~mask] = 0
    return SK, f

def extract_features(v):
    """Extract time-domain statistical features from vibration signal."""
    rms = np.sqrt(np.mean(v**2))
    abs_mean = np.mean(np.abs(v))
    return {
        'Mean': np.mean(v),
        'Std': np.std(v, ddof=1),
        'Skewness': skew(v, bias=False),
        'Kurtosis': kurtosis(v, fisher=False, bias=True),
        'Peak2Peak': np.ptp(v),
        'RMS': rms,
        'CrestFactor': np.max(v) / rms,
        'ShapeFactor': rms / abs_mean,
        'ImpulseFactor': np.max(v) / abs_mean,
        'MarginFactor': np.max(v) / (abs_mean ** 2),
        'Energy': np.sum(v**2)
    }

def monotonicity(data):
    """Calculate monotonicity score for each feature column."""
    scores = {}
    for col in data.columns:
        values = data[col].values
        n = len(values)
        if n < 2:
            scores[col] = 0.0
            continue
        diffs = np.diff(values)
        pos_count = np.sum(diffs > 0)
        neg_count = np.sum(diffs < 0)
        scores[col] = np.abs(pos_count - neg_count) / (n - 1)
    return pd.Series(scores)

class Autoencoder:
    def __init__(self, input_dim, encoding_dim=16, bottleneck_dim=1, learning_rate=0.01, momentum=0.9, seed=None):
        np.random.seed(seed)
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.bottleneck_dim = bottleneck_dim
        self.lr = learning_rate
        self.momentum = momentum
        
        # He initialization for weights
        self.W1 = np.random.randn(input_dim, encoding_dim) * np.sqrt(2./input_dim)
        self.b1 = np.zeros(encoding_dim)
        self.W2 = np.random.randn(encoding_dim, bottleneck_dim) * np.sqrt(2./encoding_dim)
        self.b2 = np.zeros(bottleneck_dim)
        self.W3 = np.random.randn(bottleneck_dim, encoding_dim) * np.sqrt(2./bottleneck_dim)
        self.b3 = np.zeros(encoding_dim)
        self.W4 = np.random.randn(encoding_dim, input_dim) * np.sqrt(2./encoding_dim)
        self.b4 = np.zeros(input_dim)
        
        # Momentum buffers
        self.vW1 = np.zeros_like(self.W1)
        self.vW2 = np.zeros_like(self.W2)
        self.vW3 = np.zeros_like(self.W3)
        self.vW4 = np.zeros_like(self.W4)

    def relu(self, x):
        return np.maximum(0, x)

    def relu_deriv(self, x):
        return (x > 0).astype(float)

    def forward(self, x):
        """Forward pass through encoder and decoder."""
        # Encoder
        self.z1 = np.dot(x, self.W1) + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2  # Bottleneck
        
        # Decoder
        self.z3 = np.dot(self.z2, self.W3) + self.b3
        self.a3 = self.relu(self.z3)
        self.z4 = np.dot(self.a3, self.W4) + self.b4
        return self.z4

    def compute_loss(self, x, x_hat):
        """Mean squared error loss."""
        return np.mean((x - x_hat)**2)

    def backward(self, x, x_hat):
        """Backpropagation with momentum."""
        delta4 = (x_hat - x) / x.shape[0]
        delta3 = np.dot(delta4, self.W4.T) * self.relu_deriv(self.z3)
        delta2 = np.dot(delta3, self.W3.T)
        delta1 = np.dot(delta2, self.W2.T) * self.relu_deriv(self.z1)
        
        # Update weights with momentum
        self.vW4 = self.momentum * self.vW4 + np.dot(self.a3.T, delta4)
        self.W4 -= self.lr * self.vW4
        self.b4 -= self.lr * np.sum(delta4, axis=0)
        
        self.vW3 = self.momentum * self.vW3 + np.dot(self.z2.T, delta3)
        self.W3 -= self.lr * self.vW3
        self.b3 -= self.lr * np.sum(delta3, axis=0)
        
        self.vW2 = self.momentum * self.vW2 + np.dot(self.a1.T, delta2)
        self.W2 -= self.lr * self.vW2
        self.b2 -= self.lr * np.sum(delta2, axis=0)
        
        self.vW1 = self.momentum * self.vW1 + np.dot(x.T, delta1)
        self.W1 -= self.lr * self.vW1
        self.b1 -= self.lr * np.sum(delta1, axis=0)

    def fit(self, X, epochs=500, batch_size=32, validation_split=0.2):
        """Train autoencoder with early stopping."""
        split = int(X.shape[0] * (1 - validation_split))
        X_train, X_val = X[:split], X[split:]
        best_loss, patience, patience_counter = float('inf'), 20, 0
        
        for epoch in range(epochs):
            np.random.shuffle(X_train)
            # Mini-batch training
            for i in range(0, X_train.shape[0], batch_size):
                batch = X_train[i:i+batch_size]
                x_hat = self.forward(batch)
                self.backward(batch, x_hat)
            # Validation
            val_loss = self.compute_loss(X_val, self.forward(X_val))
            if val_loss < best_loss:
                best_loss, patience_counter = val_loss, 0
            else:
                patience_counter +=1
                if patience_counter >= patience:
                    break

    def encode(self, X):
        """Encode input to bottleneck layer."""
        z1 = np.dot(X, self.W1) + self.b1
        a1 = self.relu(z1)
        return np.dot(a1, self.W2) + self.b2

    def compute_reconstruction_error(self, X):
        """Calculate reconstruction error per sample."""
        return np.mean((X - self.forward(X))**2, axis=1)

# Main processing
if __name__ == "__main__":
    data_dir = 'WindTurbineHighSpeedBearingPrognosis-Data-main'
    data_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.mat')])
    fs = 97656  # Sampling frequency
    BREAK_DATE = datetime(2013, 3, 27)

    # Feature extraction and preprocessing
    features, dates = [], []
    print("Extracting features from vibration data...")
    for i, file in enumerate(data_files):
        print(f"Processing file {i+1}/{len(data_files)}: {file}")
        data = loadmat(os.path.join(data_dir, file))
        v = data['vibration'].ravel()
        v_envelope = np.abs(hilbert(v))  # Hilbert transform for envelope
        date = parse_date_from_filename(file)
        dates.append(date)
        
        # Compute time and spectral features
        try:
            SK, _ = pkurtosis(v, fs=fs)
        except:
            SK = np.zeros(100)  # Fallback if pkurtosis fails
        
        feat = extract_features(v_envelope)
        feat.update({
            'SKMean': np.nanmean(SK),
            'SKStd': np.nanstd(SK, ddof=1),
            'SKSkewness': skew(SK, bias=False) if len(SK) > 0 else 0,
            'SKKurtosis': kurtosis(SK, fisher=False, bias=True) if len(SK) > 0 else 0
        })
        features.append(feat)

    feature_table = pd.DataFrame(features, index=dates)
    feature_table_smooth = feature_table.rolling(window=6, min_periods=1).mean()

    # Feature selection based on monotonicity
    train_data = feature_table_smooth[feature_table_smooth.index < BREAK_DATE]
    mono_scores = monotonicity(train_data)
    selected_features = mono_scores[mono_scores > 0.3].index.tolist()

    if not selected_features:
        selected_features = ['RMS', 'SKMean', 'Kurtosis']  # Default features
        print("No features selected, using defaults:", selected_features)

    # Manual data normalization
    train_mean = train_data[selected_features].mean(axis=0)
    train_std = train_data[selected_features].std(axis=0)
    train_norm = ((train_data[selected_features] - train_mean) / train_std).values
    full_norm = ((feature_table_smooth[selected_features] - train_mean) / train_std).values

    # Train autoencoder and get best health indicator
    print("\nTraining autoencoder...")
    autoencoder = Autoencoder(input_dim=train_norm.shape[1], encoding_dim=8, learning_rate=0.001, seed=42)
    autoencoder.fit(train_norm)

    # Get best health indicator
    print("Calculating health indicators...")
    recon_errors = autoencoder.compute_reconstruction_error(full_norm)
    best_hi = pd.Series(recon_errors).rolling(6, min_periods=1).mean().values

    # Normalize health indicator and set threshold
    best_hi = best_hi - np.min(best_hi)  # Start from 0
    threshold = np.max(best_hi) * 1.1  # Failure threshold (10% above max observed)
    n = len(best_hi)
    time_index = np.arange(n)

    print(f"Health indicator range: {np.min(best_hi):.4f} to {np.max(best_hi):.4f}")
    print(f"Threshold set to: {threshold:.4f}")

    # Save HI and threshold for RUL prediction
    hi_data = pd.DataFrame({
        'Time': time_index,
        'Date': dates,
        'HealthIndicator': best_hi
    })
    hi_data.to_csv('health_indicator.csv', index=False)
    
    with open('threshold.txt', 'w') as f:
        f.write(str(threshold))
    
    print("Health indicator data saved to 'health_indicator.csv'")
    print("Threshold saved to 'threshold.txt'")


    # Plot : Health indicator and model fit
    plt.figure(figsize=(12, 6))
    plt.plot(time_index, best_hi, 'bo-', label='Measured HI', markersize=4)
    plt.xlabel('Time (days)')
    plt.ylabel('Health Indicator')
    plt.title('Health Indicator Trend')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    #plt.savefig('health_indicator_trend.png')
    plt.show()


        # Normalize health indicator and set threshold
    best_hi = best_hi - np.min(best_hi)  # Start from 0
    threshold = np.max(best_hi)  # Failure threshold (10% above max observed)
    n = len(best_hi)
    time_index = np.arange(n)

    print(f"Health indicator range: {np.min(best_hi):.4f} to {np.max(best_hi):.4f}")
    print(f"Threshold set to: {threshold:.4f}")

    # ----------------------
    # Compute RUL
    # ----------------------
    fail_idx = np.where(best_hi >= threshold)[0]
    fail_point = fail_idx[0] if len(fail_idx) > 0 else n - 1
    RUL = (fail_point - time_index).astype(int)

    # ----------------------
    # Save HI + selected features + RUL
    # ----------------------
    hi_data = feature_table_smooth.copy()
    hi_data["Time"] = time_index
    hi_data["Date"] = dates
    hi_data["HealthIndicator"] = best_hi
    hi_data["RUL"] = RUL

    # Reorder columns (time, date, HI, RUL, features…)
    cols = ["Time", "Date", "HealthIndicator", "RUL"] + [
        c for c in hi_data.columns if c not in ["Time", "Date", "HealthIndicator", "RUL"]
    ]
    hi_data = hi_data[cols]

    hi_data.to_csv("health_indicator.csv", index=False)

    with open("threshold.txt", "w") as f:
        f.write(str(threshold))

    print("Health indicator + features + RUL saved to 'health_indicator.csv'")
    print("Threshold saved to 'threshold.txt'")
    np.save("train_mean.npy", train_mean.values)
    np.save("train_std.npy", train_std.values)
    np.save("HI_max_train.npy", np.max(best_hi))


    # ----------------------
    # Plot HI with threshold
    # ----------------------
    plt.figure(figsize=(12, 6))
    plt.plot(time_index, best_hi, 'bo-', label="Measured HI", markersize=4)
    plt.axhline(y=threshold, color='r', linestyle='--', label="Threshold")
    plt.xlabel("Time (steps)")
    plt.ylabel("Health Indicator")
    plt.title("Health Indicator Trend")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ----------------------
    # Plot RUL curve
    # ----------------------
    plt.figure(figsize=(12, 6))
    plt.plot(time_index, RUL, 'g-', label="RUL")
    plt.xlabel("Time (steps)")
    plt.ylabel("Remaining Useful Life (steps)")
    plt.title("RUL Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ==========================================================
    # 🧠 SAVE TRAINED AUTOENCODER + FEATURE METADATA
    # ==========================================================
    import joblib

    # Save feature normalization statistics for real-time inference
    joblib.dump({
        "mean": train_mean,
        "std": train_std
    }, "feature_norm.pkl")

    print("✅ Feature normalization stats saved as feature_norm.pkl")

    # Save both the trained autoencoder and the feature list it used
    joblib.dump({
        "autoencoder": autoencoder,
        "selected_features": selected_features
    }, "autoencoder_model.pkl")

    print("\n✅ Autoencoder + selected feature list saved as 'autoencoder_model.pkl'")

    # Optional verification
    try:
        data = joblib.load("autoencoder_model.pkl")
        print("✅ Verified reload.")
        print("Features used:", data["selected_features"])
    except Exception as e:
        print("⚠️ Verification failed:", e)


    


