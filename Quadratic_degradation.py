import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

class QuadraticDegradationModel:
    def __init__(self, threshold, forgetting_factor=0.99):
        # Initialize model parameters for quadratic degradation
        self.params = np.array([0.0, 0.0, 0.0])  # [a0, a1, a2] for HI = a0 + a1*t + a2*t^2
        self.cov = np.eye(3) * 1e6  # Large initial covariance
        self.threshold = threshold
        self.forgetting_factor = forgetting_factor
        self.slope_detection_level = 0.001
        self.slope_detected = False
        self.slope_detection_time = None
        self.initial_hi = None
    
    def model(self, t):
        """Quadratic degradation model: HI = a0 + a1*t + a2*t^2"""
        return self.params[0] + self.params[1]*t + self.params[2]*(t**2)
    
    def derivative(self, t):
        """Derivative of the degradation model"""
        return self.params[1] + 2*self.params[2]*t
    
    def update(self, current_time, hi_value):
        """Recursive least squares update of model parameters"""
        if self.initial_hi is None:
            self.initial_hi = hi_value
            
        # Feature vector: [1, t, t^2]
        phi = np.array([1, current_time, current_time**2])
        
        # Prediction
        predicted_hi = np.dot(phi, self.params)
        
        # Residual
        residual = hi_value - predicted_hi
        
        # Kalman gain
        S = np.dot(phi, np.dot(self.cov, phi)) + 1.0
        K = np.dot(self.cov, phi) / S
        
        # Parameter update
        self.params += K * residual
        
        # Covariance update
        self.cov = (self.cov - np.outer(K, np.dot(phi, self.cov))) / self.forgetting_factor
        
        # Slope detection
        derivative_value = self.derivative(current_time)
        if not self.slope_detected and derivative_value > self.slope_detection_level:
            self.slope_detected = True
            self.slope_detection_time = current_time
            print(f"Slope detected at day {current_time}, derivative={derivative_value:.6f}")
    
    def predict_rul(self, current_time, hi_value, threshold, num_samples=5000):
        """Predict RUL distribution using current model parameters"""
        # Generate parameter samples
        try:
            param_samples = np.random.multivariate_normal(
                self.params, self.cov, num_samples
            )
        except:
            # Fallback if covariance issues
            param_samples = self.params + np.sqrt(np.diag(self.cov)) * np.random.randn(num_samples, 3)
        
        # Solve quadratic equation for RUL
        rul_samples = np.zeros(num_samples)
        valid = np.zeros(num_samples, dtype=bool)
        
        for i in range(num_samples):
            a0, a1, a2 = param_samples[i]
            
            # Current degradation at t = current_time
            current_deg = a0 + a1*current_time + a2*(current_time**2)
            
            # Quadratic equation: a2*RUL^2 + (a1 + 2*a2*current_time)*RUL + (current_deg - threshold) = 0
            A = a2
            B = a1 + 2*a2*current_time
            C = current_deg - threshold
            
            # Only consider when A != 0 and discriminant is positive
            if abs(A) > 1e-6:
                discriminant = B**2 - 4*A*C
                if discriminant >= 0:
                    # Compute both roots
                    root1 = (-B + np.sqrt(discriminant)) / (2*A)
                    root2 = (-B - np.sqrt(discriminant)) / (2*A)
                    
                    # Select the positive root that makes sense
                    roots = [r for r in [root1, root2] if r > 0]
                    if roots:
                        rul_samples[i] = min(roots)
                        valid[i] = True
            else:
                # When A is near zero, use linear approximation
                if abs(B) > 1e-6:
                    rul = -C / B
                    if rul > 0:
                        rul_samples[i] = rul
                        valid[i] = True
        
        # Filter valid predictions
        rul_samples = rul_samples[valid]
        if len(rul_samples) == 0:
            return np.nan, [np.nan, np.nan], (None, None)
        
        # Compute statistics
        estRUL = np.median(rul_samples)
        ci = np.percentile(rul_samples, [5, 95])
        pdf, bins = np.histogram(rul_samples, bins=50, density=True)
        pdf = pdf / np.sum(pdf) if np.sum(pdf) > 0 else pdf
        return estRUL, ci, (bins, pdf)

# Main processing for RUL prediction
if __name__ == "__main__":
    # Load health indicator data
    hi_df = pd.read_csv('health_indicator.csv')
    best_hi = hi_df['HealthIndicator'].values
    dates = hi_df['Date'].tolist()
    
    # Load threshold from text file
    with open('threshold.txt', 'r') as f:
        threshold = float(f.read().strip())
    
    n = len(best_hi)
    time_index = np.arange(n)
    
    print(f"Loaded health indicator with {n} data points")
    print(f"Health indicator range: {np.min(best_hi):.4f} to {np.max(best_hi):.4f}")
    print(f"Threshold: {threshold:.4f}")

    # Initialize quadratic degradation model
    print("\nInitializing quadratic degradation model...")
    model = QuadraticDegradationModel(threshold, forgetting_factor=0.98)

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
        valid_ruls = estRULs[valid_indices]
        window_size = max(5, min(21, len(valid_ruls) // 2 * 2 + 1))  # Ensure odd number
        poly_order = 2
        smoothed_ruls = savgol_filter(valid_ruls, window_size, poly_order)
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
        plt.plot(t_future, hi_future, 'r-', label='Quadratic Model Fit')
    plt.axhline(threshold, color='g', linestyle='--', label='Failure Threshold')
    if model.slope_detection_time:
        plt.axvline(model.slope_detection_time, color='m', linestyle=':', label='Slope Detected')
    plt.xlabel('Time (days)')
    plt.ylabel('Health Indicator')
    plt.title('Health Indicator Trend with Quadratic Model Fit')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    #plt.savefig('health_indicator_trend_quadratic.png')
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
        #plt.ylim(0, min(1.5*y_max, 2*np.max(trueRULs)))
        
    if model.slope_detection_time:
        plt.axvline(model.slope_detection_time, color='r', linestyle='--', label='Slope Detected')
        
    plt.xlabel('Time (days)')
    plt.ylabel('RUL (days)')
    plt.title('RUL Prediction Over Time (Quadratic Model)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('rul_prediction_quadratic.png')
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
        plt.title(f'RUL Distribution at Day {last_valid} (Quadratic Model)')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        #plt.savefig('rul_distribution_quadratic.png')
        plt.show()

    # Alpha-lambda plot with smoothed RUL
    alpha = 0.2
    within_bound = np.zeros(n)
    for i in range(n):
        if np.isnan(estRULs_smoothed[i]) or np.isnan(trueRULs[i]):
            continue
        lb = (1 - alpha) * trueRULs[i]
        ub = (1 + alpha) * trueRULs[i]
        within_bound[i] = lb <= estRULs_smoothed[i] <= ub

    plt.figure(figsize=(12, 6))
    plt.plot(time_index, trueRULs, 'g-', label='True RUL')
    if np.any(valid_indices):
        plt.plot(time_index[valid_indices], estRULs_smoothed[valid_indices], 'r-', label='Estimated RUL (Smoothed)')
        plt.fill_between(time_index[valid_indices], 
                         (1-alpha)*trueRULs[valid_indices], 
                         (1+alpha)*trueRULs[valid_indices], 
                         color='gray', alpha=0.3, label=f'{int(100*(1-alpha))}% Bound')
    if model.slope_detection_time:
        plt.axvline(model.slope_detection_time, color='r', linestyle='--', label='Slope Detected')
    plt.xlabel('Time (days)')
    plt.ylabel('RUL (days)')
    plt.title('α-λ Plot for RUL Predictions (Quadratic Model)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    #plt.savefig('alpha_lambda_plot_quadratic.png')
    plt.show()

    # Probability within alpha bound
    if np.any(within_bound):
        prob_within = np.cumsum(within_bound) / (np.arange(n) + 1e-10)
        plt.figure(figsize=(12, 6))
        plt.plot(time_index, prob_within)
        plt.xlabel('Time (days)')
        plt.ylabel('Probability')
        plt.title(f'Probability of RUL within {int(100*(1-alpha))}% Bound (Quadratic Model)')
        plt.grid(True)
        plt.tight_layout()
        #plt.savefig('probability_within_bound_quadratic.png')
        plt.show()

    print("\nAll plots generated successfully!")
