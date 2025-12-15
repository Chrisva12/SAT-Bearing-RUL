import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class ExponentialDegradationModel:
    def __init__(self, threshold):
        # Initialize model parameters for increasing degradation
        self.theta = 0.0          # Initial offset parameter
        self.theta_var = 1e6      # Large initial variance
        self.beta = 0.01          # Initial scale parameter
        self.beta_var = 1e6       # Large initial variance
        self.phi = 0.1            # Positive exponential growth rate
        self.noise_var = (0.01 * threshold) ** 2
        self.slope_detection_level = 0.001
        self.slope_detected = False
        self.slope_detection_time = None
    
    def model(self, t):
        """Exponential degradation model: HI = theta + beta*exp(phi*t)"""
        return self.theta + self.beta * np.exp(self.phi * t)
    
    def derivative(self, t):
        """Derivative of the degradation model"""
        return self.beta * self.phi * np.exp(self.phi * t)
    
    def update(self, current_time, hi_value):
        """Bayesian update of model parameters"""
        # Prediction
        predicted_hi = self.model(current_time)
        
        # Residual
        residual = hi_value - predicted_hi
        
        # Jacobian (sensitivity matrix)
        J = np.array([
            1,  # dHI/dtheta
            np.exp(self.phi * current_time)  # dHI/dbeta
        ])
        
        # Parameter covariance matrix
        P = np.diag([self.theta_var, self.beta_var])
        
        # Residual variance
        residual_var = J.dot(P).dot(J) + self.noise_var
        
        # Kalman gain
        K = P.dot(J) / residual_var
        
        # Parameter updates
        self.theta += K[0] * residual
        self.beta += K[1] * residual
        
        # Parameter variance updates
        self.theta_var = (1 - K[0] * J[0]) * self.theta_var
        self.beta_var = (1 - K[1] * J[1]) * self.beta_var
        
        # Slope detection - ensure we're detecting positive slope
        derivative_value = self.derivative(current_time)
        if not self.slope_detected and derivative_value > self.slope_detection_level:
            self.slope_detected = True
            self.slope_detection_time = current_time
            print(f"Slope detected at day {current_time}, derivative={derivative_value:.6f}")
    
    def predict_rul(self, current_time, hi_value, threshold, num_samples=5000):
        """Predict RUL distribution using current model parameters"""
        # Monte Carlo simulation for uncertainty propagation
        theta_samples = self.theta + np.sqrt(self.theta_var) * np.random.randn(num_samples)
        beta_samples = self.beta + np.sqrt(self.beta_var) * np.random.randn(num_samples)
        phi_samples = self.phi + 0.001 * np.random.randn(num_samples)  # Small variation in phi
        
        # Solve for time when HI reaches threshold
        t_failure = np.zeros(num_samples)
        valid = np.zeros(num_samples, dtype=bool)
        
        # Vectorized solution for failure time
        with np.errstate(divide='ignore', invalid='ignore'):
            # Analytical solution: t = (1/phi) * log((threshold - theta)/beta)
            ratio = (threshold - theta_samples) / beta_samples
            valid = (ratio > 0) & (phi_samples > 0)
            t_failure[valid] = np.log(ratio[valid]) / phi_samples[valid]
        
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

    # Initialize degradation model
    print("\nInitializing degradation model...")
    model = ExponentialDegradationModel(threshold)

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
        plt.plot(t_future, hi_future, 'r--', label='Model Fit')
    plt.axhline(threshold, color='g', linestyle='--', label='Failure Threshold')
    if model.slope_detection_time:
        plt.axvline(model.slope_detection_time, color='m', linestyle=':', label='Slope Detected')
    plt.xlabel('Time (days)')
    plt.ylabel('Health Indicator')
    plt.title('Health Indicator Trend')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    #plt.savefig('health_indicator_trend.png')
    plt.show()

    # Plot 2: RUL prediction over time
    plt.figure(figsize=(12, 6))
    plt.plot(time_index, trueRULs, 'g-', label='True RUL')
    valid_indices = ~np.isnan(estRULs)
    if np.any(valid_indices):
        plt.plot(time_index[valid_indices], estRULs[valid_indices], 'b-', label='Estimated RUL')
        plt.fill_between(time_index[valid_indices], 
                         CIRULs[valid_indices, 0], 
                         CIRULs[valid_indices, 1], 
                         color='b', alpha=0.2, label='90% CI')
    if model.slope_detection_time:
        plt.axvline(model.slope_detection_time, color='r', linestyle='--', label='Slope Detected')
    plt.xlabel('Time (days)')
    plt.ylabel('RUL (days)')
    plt.title('RUL Prediction Over Time')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    #plt.savefig('rul_prediction.png')
    plt.show()

    # Plot 3: RUL distribution at last time step
    last_valid = np.where(valid_indices)[0][-1] if np.any(valid_indices) else None
    if last_valid is not None and pdfRULs[last_valid] is not None:
        bins, pdf = pdfRULs[last_valid]
        plt.figure(figsize=(12, 6))
        plt.bar(bins[:-1], pdf, width=np.diff(bins), align='edge', alpha=0.7)
        plt.axvline(estRULs[last_valid], color='r', linestyle='-', label='Estimated RUL')
        plt.axvline(CIRULs[last_valid, 0], color='r', linestyle='--', label='90% CI')
        plt.axvline(CIRULs[last_valid, 1], color='r', linestyle='--')
        plt.axvline(trueRULs[last_valid], color='g', linestyle='-', label='True RUL')
        plt.xlabel('Remaining Useful Life (days)')
        plt.ylabel('Probability Density')
        plt.title(f'RUL Distribution at Day {last_valid}')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        #plt.savefig('rul_distribution.png')
        plt.show()

    # Alpha-lambda plot
    alpha = 0.2
    within_bound = np.zeros(n)
    for i in range(n):
        if np.isnan(estRULs[i]) or np.isnan(trueRULs[i]):
            continue
        lb = (1 - alpha) * trueRULs[i]
        ub = (1 + alpha) * trueRULs[i]
        within_bound[i] = lb <= estRULs[i] <= ub

    plt.figure(figsize=(12, 6))
    plt.plot(time_index, trueRULs, 'g-', label='True RUL')
    if np.any(valid_indices):
        plt.plot(time_index[valid_indices], estRULs[valid_indices], 'b-', label='Estimated RUL')
        plt.fill_between(time_index[valid_indices], 
                         (1-alpha)*trueRULs[valid_indices], 
                         (1+alpha)*trueRULs[valid_indices], 
                         color='gray', alpha=0.3, label=f'{int(100*(1-alpha))}% Bound')
    if model.slope_detection_time:
        plt.axvline(model.slope_detection_time, color='r', linestyle='--', label='Slope Detected')
    plt.xlabel('Time (days)')
    plt.ylabel('RUL (days)')
    plt.title('α-λ Plot for RUL Predictions')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    #plt.savefig('alpha_lambda_plot.png')
    plt.show()

    # Probability within alpha bound
    if np.any(within_bound):
        prob_within = np.cumsum(within_bound) / (np.arange(n) + 1e-10)
        plt.figure(figsize=(12, 6))
        plt.plot(time_index, prob_within)
        plt.xlabel('Time (days)')
        plt.ylabel('Probability')
        plt.title(f'Probability of RUL within {int(100*(1-alpha))}% Bound')
        plt.grid(True)
        plt.tight_layout()
        #plt.savefig('probability_within_bound.png')
        plt.show()

    print("\nAll plots generated successfully!")
