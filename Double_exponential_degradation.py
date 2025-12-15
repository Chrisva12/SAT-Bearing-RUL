import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import warnings

# Suppress warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)

class DoubleExponentialDegradationModel:
    def __init__(self, threshold):
        # Initialize model parameters for increasing degradation
        self.theta = 0.0          # Initial offset parameter
        self.beta1 = 0.01         # Initial scale parameter for fast degradation
        self.beta2 = 0.001        # Initial scale parameter for slow degradation
        self.phi1 = 0.1           # Fast exponential growth rate
        self.phi2 = 0.01          # Slow exponential growth rate
        self.noise_var = (0.01 * threshold) ** 2
        self.slope_detection_level = 0.001
        self.slope_detected = False
        self.slope_detection_time = None
        
        # Initialize covariance matrix for parameters
        self.cov = np.diag([1e6, 1e6, 1e6])  # Large initial variances
    
    def model(self, t):
        """Double exponential degradation model: HI = theta + beta1*exp(phi1*t) + beta2*exp(phi2*t)"""
        return self.theta + self.beta1 * np.exp(self.phi1 * t) + self.beta2 * np.exp(self.phi2 * t)
    
    def derivative(self, t):
        """Derivative of the degradation model"""
        return self.beta1 * self.phi1 * np.exp(self.phi1 * t) + self.beta2 * self.phi2 * np.exp(self.phi2 * t)
    
    def update(self, current_time, hi_value):
        """Bayesian update of model parameters"""
        # Prediction
        predicted_hi = self.model(current_time)
        
        # Residual
        residual = hi_value - predicted_hi
        
        # Jacobian (sensitivity matrix)
        J = np.array([
            1,  # dHI/dtheta
            np.exp(self.phi1 * current_time),  # dHI/dbeta1
            np.exp(self.phi2 * current_time)   # dHI/dbeta2
        ])
        
        # Residual variance
        residual_var = J.dot(self.cov).dot(J) + self.noise_var
        
        # Kalman gain
        K = self.cov.dot(J) / residual_var
        
        # Parameter updates
        params = np.array([self.theta, self.beta1, self.beta2])
        params += K * residual
        self.theta, self.beta1, self.beta2 = params
        
        # Covariance update
        self.cov = (np.eye(3) - np.outer(K, J)).dot(self.cov)
        
        # Slope detection - ensure we're detecting positive slope
        derivative_value = self.derivative(current_time)
        if not self.slope_detected and derivative_value > self.slope_detection_level:
            self.slope_detected = True
            self.slope_detection_time = current_time
            print(f"Slope detected at day {current_time}, derivative={derivative_value:.6f}")
    
    def predict_rul(self, current_time, hi_value, threshold, num_samples=5000):
        """Predict RUL distribution using current model parameters"""
        # Generate samples from parameter distributions
        try:
            samples = np.random.multivariate_normal(
                mean=[self.theta, self.beta1, self.beta2],
                cov=self.cov,
                size=num_samples
            )
        except:
            # Fallback to independent sampling if covariance matrix issues
            samples = np.column_stack([
                self.theta + np.sqrt(self.cov[0, 0]) * np.random.randn(num_samples),
                self.beta1 + np.sqrt(self.cov[1, 1]) * np.random.randn(num_samples),
                self.beta2 + np.sqrt(self.cov[2, 2]) * np.random.randn(num_samples)
            ])
        
        # Add small variation to growth rates
        phi1_samples = self.phi1 + 0.001 * np.random.randn(num_samples)
        phi2_samples = self.phi2 + 0.0005 * np.random.randn(num_samples)
        
        # Solve for time when HI reaches threshold
        t_failure = np.zeros(num_samples)
        valid = np.zeros(num_samples, dtype=bool)
        
        # Vectorized solution for failure time
        for i in range(num_samples):
            theta_i, beta1_i, beta2_i = samples[i]
            phi1_i = phi1_samples[i]
            phi2_i = phi2_samples[i]
            
            # Define the function to solve
            def func(t):
                return theta_i + beta1_i * np.exp(phi1_i * t) + beta2_i * np.exp(phi2_i * t) - threshold
            
            # Only attempt solution if derivative is positive
            deriv = beta1_i * phi1_i * np.exp(phi1_i * current_time) + beta2_i * phi2_i * np.exp(phi2_i * current_time)
            if deriv <= 0:
                continue
            
            # Find root using bounded method
            try:
                # Find reasonable bounds
                t_low = current_time
                t_high = current_time + 10000  # Large upper bound
                
                # Ensure we bracket the root
                while func(t_high) < 0:
                    t_high *= 2
                    if t_high > current_time + 50000:  # Safety break
                        break
                
                # Bisection method
                max_iter = 50
                for _ in range(max_iter):
                    t_mid = (t_low + t_high) / 2
                    f_mid = func(t_mid)
                    if abs(f_mid) < 1e-6 or (t_high - t_low) < 1e-6:
                        break
                    if f_mid > 0:
                        t_high = t_mid
                    else:
                        t_low = t_mid
                
                t_failure[i] = t_mid
                valid[i] = True
            except:
                continue
        
        # Filter valid predictions
        t_failure = t_failure[valid]
        if len(t_failure) == 0:
            return np.nan, [np.nan, np.nan], (None, None)
        
        rul_samples = t_failure - current_time
        rul_samples = rul_samples[rul_samples > 0]  # Only consider positive RUL
        
        if len(rul_samples) == 0:
            return np.nan, [np.nan, np.nan], (None, None)
        
        # Compute statistics
        estRUL = np.median(rul_samples)
        ci = np.percentile(rul_samples, [5, 95])
        pdf, bins = np.histogram(rul_samples, bins=50, density=True)
        pdf = pdf / np.sum(pdf) if np.sum(pdf) > 0 else pdf
        return estRUL, ci, (bins, pdf)

if __name__ == "__main__":
    # Load health indicator data
    hi_data = pd.read_csv('health_indicator.csv')
    best_hi = hi_data['HealthIndicator'].values
    time_index = hi_data['Time'].values
    n = len(best_hi)
    
    # Load threshold
    with open('threshold.txt', 'r') as f:
        threshold = float(f.read())
    
    print(f"Loaded health indicator data with {n} points")
    print(f"Threshold: {threshold:.4f}")
    
    # Initialize degradation model
    print("\nInitializing degradation model...")
    model = DoubleExponentialDegradationModel(threshold)
    
    # Storage for predictions
    estRULs = np.full(n, np.nan)
    trueRULs = n - 1 - time_index
    CIRULs = np.full((n, 2), np.nan)
    pdfRULs = [None] * n
    
    # RUL prediction loop
    print("Running RUL predictions...")
    for current_day in range(n):
        # Update model with new HI observation
        model.update(current_day, best_hi[current_day])
        
        # Skip prediction if slope not detected yet
        if not model.slope_detected:
            continue
            
        # Predict RUL
        estRUL, ci, pdf_data = model.predict_rul(current_day, best_hi[current_day], threshold)
        
        # Store results
        estRULs[current_day] = estRUL
        CIRULs[current_day] = ci
        pdfRULs[current_day] = pdf_data
    
        # Print progress
        if not np.isnan(estRUL):
            print(f"Day {current_day}: HI={best_hi[current_day]:.4f}, RUL={estRUL:.1f} days")
    
    # Apply smoothing to RUL estimates using Savitzky-Golay filter
    print("\nSmoothing RUL estimates...")
    valid_indices = ~np.isnan(estRULs)
    if np.any(valid_indices):
        # Only apply smoothing where we have valid RUL estimates
        valid_ruls = estRULs[valid_indices]
        
        # Determine window size (odd number, about 15% of data points)
        window_size = max(5, min(21, len(valid_ruls) // 2 * 2 + 1))  # Ensure odd number
        poly_order = 2  # Quadratic polynomial
        
        # Apply Savitzky-Golay filter
        smoothed_ruls = savgol_filter(valid_ruls, window_size, poly_order)
        
        # Create new array for smoothed RULs
        estRULs_smoothed = np.full_like(estRULs, np.nan)
        estRULs_smoothed[valid_indices] = smoothed_ruls
        
        print(f"Applied Savitzky-Golay smoothing with window size={window_size}, polynomial order={poly_order}")
    else:
        estRULs_smoothed = np.full_like(estRULs, np.nan)
        print("No valid RUL estimates for smoothing")
    
    # ====================
    # PLOTTING SECTION
    # ====================
    print("\nGenerating plots...")
    
    # Plot 1: Health indicator and model fit
    plt.figure(figsize=(12, 6))
    plt.plot(time_index, best_hi, 'bo-', label='Measured HI', markersize=4)
    if model.slope_detected:
        # Plot model fit for the entire range
        t_future = np.linspace(0, n * 1.5, 100)
        hi_future = model.model(t_future)
        plt.plot(t_future, hi_future, 'r-', label='Model Fit')
        
    plt.axhline(threshold, color='g', linestyle='--', label='Failure Threshold')
    if model.slope_detection_time:
        plt.axvline(model.slope_detection_time, color='m', linestyle=':', label='Slope Detected')
    plt.xlabel('Time (days)')
    plt.ylabel('Health Indicator')
    plt.title('Health Indicator Trend with Double Exponential Fit')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    #plt.savefig('health_indicator_trend_double_exp.png')
    plt.show()
    
    # Plot 2: RUL prediction over time - show both original and smoothed
    plt.figure(figsize=(12, 6))
    plt.plot(time_index, trueRULs, 'g-', label='True RUL', linewidth=2)
    valid_indices = ~np.isnan(estRULs)
    
    if np.any(valid_indices):
        # Original RUL estimates
        plt.plot(time_index[valid_indices], estRULs[valid_indices], 'b-', alpha=0.4, label='Estimated RUL (Original)')
        
        # Smoothed RUL estimates
        plt.plot(time_index[valid_indices], estRULs_smoothed[valid_indices], 'r-', linewidth=2, label='Estimated RUL (Smoothed)')
        
        # Confidence intervals - clip to reasonable values
        ci_lower = np.maximum(CIRULs[valid_indices, 0], 0)  # Don't allow negative RUL
        ci_upper = np.minimum(CIRULs[valid_indices, 1], 2*np.max(trueRULs))  # Cap at 2x max true RUL
        
        # Only fill where we have both smoothed RUL and valid CI
        valid_ci = (~np.isnan(ci_lower)) & (~np.isnan(ci_upper))
        plt.fill_between(time_index[valid_indices][valid_ci], 
                         ci_lower[valid_ci], 
                         ci_upper[valid_ci], 
                         color='gray', alpha=0.2, label='90% CI')
        
        # Set reasonable y-axis limits
        y_max = max(np.nanmax(trueRULs), np.nanmax(estRULs_smoothed), np.nanmax(ci_upper))
        plt.ylim(0, min(1.5*y_max, 2*np.max(trueRULs)))
        
    if model.slope_detection_time:
        plt.axvline(model.slope_detection_time, color='r', linestyle='--', label='Slope Detected')
        
    plt.xlabel('Time (days)')
    plt.ylabel('RUL (days)')
    plt.title('RUL Prediction Over Time (Double Exponential Model)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    #plt.savefig('rul_prediction_double_exp_smoothed.png')
    plt.show()
    
    # Plot 3: RUL distribution at last time step
    last_valid = np.where(valid_indices)[0][-1] if np.any(valid_indices) else None
    if last_valid is not None and pdfRULs[last_valid] is not None:
        bins, pdf = pdfRULs[last_valid]
        plt.figure(figsize=(12, 6))
        plt.bar(bins[:-1], pdf, width=np.diff(bins), align='edge', alpha=0.7)
        plt.axvline(estRULs[last_valid], color='b', linestyle='-', alpha=0.5, label='Original RUL')
        plt.axvline(estRULs_smoothed[last_valid], color='r', linestyle='-', label='Smoothed RUL')
        plt.axvline(CIRULs[last_valid, 0], color='r', linestyle='--', label='90% CI')
        plt.axvline(CIRULs[last_valid, 1], color='r', linestyle='--')
        plt.axvline(trueRULs[last_valid], color='g', linestyle='-', label='True RUL')
        plt.xlabel('Remaining Useful Life (days)')
        plt.ylabel('Probability Density')
        plt.title(f'RUL Distribution at Day {last_valid} (Double Exponential Model)')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        #plt.savefig('rul_distribution_double_exp.png')
        plt.show()
    
    print("\nAll plots generated successfully!")
