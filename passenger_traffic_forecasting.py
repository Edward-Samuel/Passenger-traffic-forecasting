"""
Passenger Traffic Forecasting Project
=====================================

This project analyzes airline passenger data to forecast future demand using:
1. Trend and seasonal component analysis
2. Holt-Winters seasonal model
3. Hybrid approaches for improved accuracy

Author: Data Science Team
Date: January 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class PassengerTrafficForecaster:
    """
    A comprehensive forecasting system for airline passenger traffic
    """
    
    def __init__(self):
        self.data = None
        self.train_data = None
        self.test_data = None
        self.models = {}
        self.forecasts = {}
        self.metrics = {}
    
    def load_sample_data(self):
        """
        Generate sample airline passenger data with trend and seasonality
        """
        # Create date range
        dates = pd.date_range(start='2010-01-01', end='2023-12-31', freq='ME')
        
        # Generate synthetic passenger data with trend and seasonality
        np.random.seed(42)
        n = len(dates)
        
        # Base trend (growing over time)
        trend = np.linspace(100, 300, n)
        
        # Seasonal component (higher in summer months)
        seasonal = 50 * np.sin(2 * np.pi * np.arange(n) / 12) + \
                  30 * np.sin(4 * np.pi * np.arange(n) / 12)
        
        # Random noise
        noise = np.random.normal(0, 15, n)
        
        # Combine components
        passengers = trend + seasonal + noise
        passengers = np.maximum(passengers, 0)  # Ensure non-negative
        
        # Create DataFrame
        self.data = pd.DataFrame({
            'date': dates,
            'passengers': passengers
        })
        self.data.set_index('date', inplace=True)
        
        print(f"Generated sample data: {len(self.data)} monthly observations")
        print(f"Date range: {self.data.index.min()} to {self.data.index.max()}")
        
        return self.data
    
    def split_data(self, test_size=24):
        """
        Split data into training and testing sets
        """
        split_point = len(self.data) - test_size
        self.train_data = self.data.iloc[:split_point]
        self.test_data = self.data.iloc[split_point:]
        
        print(f"Training data: {len(self.train_data)} observations")
        print(f"Testing data: {len(self.test_data)} observations")
    
    def analyze_components(self):
        """
        Task 1: Analyze trend and seasonal components
        """
        print("\n" + "="*50)
        print("TASK 1: TREND AND SEASONAL ANALYSIS")
        print("="*50)
        
        # Perform seasonal decomposition
        decomposition = seasonal_decompose(
            self.train_data['passengers'], 
            model='additive', 
            period=12
        )
        
        # Create comprehensive plots
        fig, axes = plt.subplots(4, 1, figsize=(15, 12))
        
        # Original data
        axes[0].plot(self.train_data.index, self.train_data['passengers'], 
                    color='blue', linewidth=2)
        axes[0].set_title('Original Passenger Data', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Passengers (thousands)')
        axes[0].grid(True, alpha=0.3)
        
        # Trend component
        axes[1].plot(decomposition.trend.index, decomposition.trend, 
                    color='red', linewidth=2)
        axes[1].set_title('Trend Component', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Trend')
        axes[1].grid(True, alpha=0.3)
        
        # Seasonal component
        axes[2].plot(decomposition.seasonal.index, decomposition.seasonal, 
                    color='green', linewidth=2)
        axes[2].set_title('Seasonal Component', fontsize=14, fontweight='bold')
        axes[2].set_ylabel('Seasonal')
        axes[2].grid(True, alpha=0.3)
        
        # Residual component
        axes[3].plot(decomposition.resid.index, decomposition.resid, 
                    color='orange', linewidth=1)
        axes[3].set_title('Residual Component', fontsize=14, fontweight='bold')
        axes[3].set_ylabel('Residuals')
        axes[3].set_xlabel('Date')
        axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('seasonal_decomposition.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Analyze seasonal patterns
        monthly_avg = self.train_data.groupby(self.train_data.index.month)['passengers'].mean()
        
        plt.figure(figsize=(12, 6))
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        plt.bar(months, monthly_avg.values, color='skyblue', alpha=0.8)
        plt.title('Average Monthly Passenger Traffic', fontsize=14, fontweight='bold')
        plt.ylabel('Average Passengers (thousands)')
        plt.xlabel('Month')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('monthly_patterns.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Statistical summary
        print("\nSeasonal Analysis Summary:")
        print(f"Peak month: {months[monthly_avg.idxmax()-1]} ({monthly_avg.max():.1f}k passengers)")
        print(f"Low month: {months[monthly_avg.idxmin()-1]} ({monthly_avg.min():.1f}k passengers)")
        print(f"Seasonal variation: {monthly_avg.max() - monthly_avg.min():.1f}k passengers")
        
        return decomposition
    
    def apply_holt_winters(self):
        """
        Task 2: Apply Holt-Winters seasonal model
        """
        print("\n" + "="*50)
        print("TASK 2: HOLT-WINTERS SEASONAL MODEL")
        print("="*50)
        
        # Try different Holt-Winters configurations
        hw_configs = {
            'additive': {'seasonal': 'add', 'trend': 'add'},
            'multiplicative': {'seasonal': 'mul', 'trend': 'add'},
            'damped_additive': {'seasonal': 'add', 'trend': 'add', 'damped_trend': True},
            'damped_multiplicative': {'seasonal': 'mul', 'trend': 'add', 'damped_trend': True}
        }
        
        best_model = None
        best_aic = float('inf')
        
        for name, config in hw_configs.items():
            try:
                model = ExponentialSmoothing(
                    self.train_data['passengers'],
                    seasonal_periods=12,
                    **config
                ).fit()
                
                if model.aic < best_aic:
                    best_aic = model.aic
                    best_model = model
                    best_config = name
                
                self.models[f'hw_{name}'] = model
                print(f"{name.replace('_', ' ').title()}: AIC = {model.aic:.2f}")
                
            except Exception as e:
                print(f"Failed to fit {name}: {str(e)}")
        
        print(f"\nBest Holt-Winters model: {best_config} (AIC: {best_aic:.2f})")
        
        # Generate forecasts
        forecast_periods = len(self.test_data)
        hw_forecast = best_model.forecast(steps=forecast_periods)
        
        # Store results
        self.forecasts['holt_winters'] = hw_forecast
        self.models['best_hw'] = best_model
        
        # Calculate simple confidence intervals using residuals
        residuals = best_model.resid
        residual_std = np.std(residuals)
        
        # Create approximate confidence intervals (95%)
        ci_lower = hw_forecast - 1.96 * residual_std
        ci_upper = hw_forecast + 1.96 * residual_std
        
        # Visualization
        plt.figure(figsize=(15, 8))
        
        # Plot training data
        plt.plot(self.train_data.index, self.train_data['passengers'], 
                label='Training Data', color='blue', linewidth=2)
        
        # Plot test data
        plt.plot(self.test_data.index, self.test_data['passengers'], 
                label='Actual', color='black', linewidth=2)
        
        # Plot forecast
        plt.plot(self.test_data.index, hw_forecast, 
                label='Holt-Winters Forecast', color='red', linewidth=2, linestyle='--')
        
        # Plot confidence intervals
        plt.fill_between(self.test_data.index, 
                        ci_lower, ci_upper,
                        alpha=0.3, color='red', label='95% Confidence Interval')
        
        plt.title('Holt-Winters Seasonal Forecasting', fontsize=16, fontweight='bold')
        plt.xlabel('Date')
        plt.ylabel('Passengers (thousands)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('holt_winters_forecast.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Calculate metrics
        mae = mean_absolute_error(self.test_data['passengers'], hw_forecast)
        rmse = np.sqrt(mean_squared_error(self.test_data['passengers'], hw_forecast))
        mape = np.mean(np.abs((self.test_data['passengers'] - hw_forecast) / 
                             self.test_data['passengers'])) * 100
        
        self.metrics['holt_winters'] = {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape
        }
        
        print(f"\nHolt-Winters Performance Metrics:")
        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"MAPE: {mape:.2f}%")
        
        return best_model, hw_forecast
    
    def interpret_results(self):
        """
        Task 3: Interpret results for operational planning
        """
        print("\n" + "="*50)
        print("TASK 3: OPERATIONAL PLANNING INSIGHTS")
        print("="*50)
        
        hw_forecast = self.forecasts['holt_winters']
        
        # Monthly forecast analysis
        forecast_df = pd.DataFrame({
            'date': self.test_data.index,
            'actual': self.test_data['passengers'].values,
            'forecast': hw_forecast.values
        })
        forecast_df['month'] = forecast_df['date'].dt.month
        forecast_df['year'] = forecast_df['date'].dt.year
        
        # Capacity planning recommendations
        print("CAPACITY PLANNING RECOMMENDATIONS:")
        print("-" * 40)
        
        # Peak demand periods
        peak_months = forecast_df.nlargest(3, 'forecast')
        print(f"\nTop 3 Peak Demand Periods:")
        for _, row in peak_months.iterrows():
            print(f"  {row['date'].strftime('%B %Y')}: {row['forecast']:.0f}k passengers")
        
        # Low demand periods
        low_months = forecast_df.nsmallest(3, 'forecast')
        print(f"\nTop 3 Low Demand Periods:")
        for _, row in low_months.iterrows():
            print(f"  {row['date'].strftime('%B %Y')}: {row['forecast']:.0f}k passengers")
        
        # Year-over-year growth
        yearly_forecast = forecast_df.groupby('year')['forecast'].mean()
        if len(yearly_forecast) > 1:
            growth_rate = ((yearly_forecast.iloc[-1] / yearly_forecast.iloc[0]) ** (1/(len(yearly_forecast)-1)) - 1) * 100
            print(f"\nProjected Annual Growth Rate: {growth_rate:.1f}%")
        
        # Seasonal capacity recommendations
        monthly_forecast = forecast_df.groupby('month')['forecast'].mean()
        base_capacity = monthly_forecast.min()
        
        print(f"\nSEASONAL CAPACITY STRATEGY:")
        print(f"Base Capacity: {base_capacity:.0f}k passengers/month")
        
        for month in range(1, 13):
            month_name = pd.Timestamp(2024, month, 1).strftime('%B')
            capacity_needed = monthly_forecast[month]
            additional_capacity = capacity_needed - base_capacity
            
            if additional_capacity > 20:
                print(f"  {month_name}: +{additional_capacity:.0f}k (HIGH season - scale up)")
            elif additional_capacity > 0:
                print(f"  {month_name}: +{additional_capacity:.0f}k (Medium season)")
            else:
                print(f"  {month_name}: {additional_capacity:.0f}k (LOW season - maintenance window)")
        
        # Risk assessment
        forecast_std = np.std(hw_forecast)
        print(f"\nRISK ASSESSMENT:")
        print(f"Forecast Volatility (Std Dev): {forecast_std:.1f}k passengers")
        print(f"Recommended Buffer Capacity: {forecast_std * 2:.0f}k passengers")
        
        return forecast_df
    
    def hybrid_approaches(self):
        """
        Task 4: Suggest improvements using hybrid approaches
        """
        print("\n" + "="*50)
        print("TASK 4: HYBRID FORECASTING APPROACHES")
        print("="*50)
        
        # Approach 1: ARIMA + Seasonal
        print("1. ARIMA + Seasonal Decomposition Hybrid")
        print("-" * 40)
        
        # Fit ARIMA to deseasonalized data
        decomposition = seasonal_decompose(self.train_data['passengers'], model='additive', period=12)
        deseasonalized = self.train_data['passengers'] - decomposition.seasonal
        
        try:
            arima_model = ARIMA(deseasonalized.dropna(), order=(1, 1, 1)).fit()
            arima_forecast = arima_model.forecast(steps=len(self.test_data))
            
            # Add back seasonality
            seasonal_pattern = decomposition.seasonal[-12:].values
            seasonal_forecast = np.tile(seasonal_pattern, len(self.test_data) // 12 + 1)[:len(self.test_data)]
            
            hybrid_arima_forecast = arima_forecast + seasonal_forecast
            self.forecasts['hybrid_arima'] = hybrid_arima_forecast
            
            # Calculate metrics
            mae_arima = mean_absolute_error(self.test_data['passengers'], hybrid_arima_forecast)
            rmse_arima = np.sqrt(mean_squared_error(self.test_data['passengers'], hybrid_arima_forecast))
            mape_arima = np.mean(np.abs((self.test_data['passengers'] - hybrid_arima_forecast) / 
                                       self.test_data['passengers'])) * 100
            
            self.metrics['hybrid_arima'] = {
                'MAE': mae_arima,
                'RMSE': rmse_arima,
                'MAPE': mape_arima
            }
            
            print(f"ARIMA Hybrid - MAE: {mae_arima:.2f}, RMSE: {rmse_arima:.2f}, MAPE: {mape_arima:.2f}%")
            
        except Exception as e:
            print(f"ARIMA hybrid failed: {str(e)}")
        
        # Approach 2: Machine Learning Ensemble
        print("\n2. Machine Learning Ensemble")
        print("-" * 40)
        
        # Prepare features
        def create_features(data):
            features = pd.DataFrame(index=data.index)
            features['month'] = data.index.month
            features['year'] = data.index.year
            features['lag_1'] = data['passengers'].shift(1)
            features['lag_12'] = data['passengers'].shift(12)
            features['rolling_3'] = data['passengers'].rolling(3).mean()
            features['rolling_12'] = data['passengers'].rolling(12).mean()
            return features.dropna()
        
        # Create training features
        train_features = create_features(self.train_data)
        train_target = self.train_data['passengers'][train_features.index]
        
        # Train Random Forest
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(train_features, train_target)
        
        # Create test features (need to extend data for lags)
        extended_data = pd.concat([self.train_data, self.test_data])
        test_features = create_features(extended_data)
        test_features = test_features[self.test_data.index[0]:]
        
        if len(test_features) > 0:
            rf_forecast = rf_model.predict(test_features)
            self.forecasts['ml_ensemble'] = rf_forecast
            
            # Calculate metrics
            mae_ml = mean_absolute_error(self.test_data['passengers'][:len(rf_forecast)], rf_forecast)
            rmse_ml = np.sqrt(mean_squared_error(self.test_data['passengers'][:len(rf_forecast)], rf_forecast))
            mape_ml = np.mean(np.abs((self.test_data['passengers'][:len(rf_forecast)] - rf_forecast) / 
                                    self.test_data['passengers'][:len(rf_forecast)])) * 100
            
            self.metrics['ml_ensemble'] = {
                'MAE': mae_ml,
                'RMSE': rmse_ml,
                'MAPE': mape_ml
            }
            
            print(f"ML Ensemble - MAE: {mae_ml:.2f}, RMSE: {rmse_ml:.2f}, MAPE: {mape_ml:.2f}%")
        
        # Approach 3: Weighted Ensemble
        print("\n3. Weighted Ensemble Combination")
        print("-" * 40)
        
        if 'holt_winters' in self.forecasts and 'hybrid_arima' in self.forecasts:
            # Simple average ensemble
            ensemble_forecast = (self.forecasts['holt_winters'] + 
                               self.forecasts['hybrid_arima'][:len(self.forecasts['holt_winters'])]) / 2
            
            self.forecasts['ensemble'] = ensemble_forecast
            
            # Calculate metrics
            mae_ens = mean_absolute_error(self.test_data['passengers'], ensemble_forecast)
            rmse_ens = np.sqrt(mean_squared_error(self.test_data['passengers'], ensemble_forecast))
            mape_ens = np.mean(np.abs((self.test_data['passengers'] - ensemble_forecast) / 
                                     self.test_data['passengers'])) * 100
            
            self.metrics['ensemble'] = {
                'MAE': mae_ens,
                'RMSE': rmse_ens,
                'MAPE': mape_ens
            }
            
            print(f"Ensemble - MAE: {mae_ens:.2f}, RMSE: {rmse_ens:.2f}, MAPE: {mape_ens:.2f}%")
        
        # Compare all models
        self.compare_models()
        
        return self.forecasts
    
    def compare_models(self):
        """
        Compare performance of all models
        """
        print("\n" + "="*60)
        print("MODEL PERFORMANCE COMPARISON")
        print("="*60)
        
        comparison_df = pd.DataFrame(self.metrics).T
        comparison_df = comparison_df.round(2)
        
        print(comparison_df.to_string())
        
        # Find best model
        best_model = comparison_df['MAPE'].idxmin()
        print(f"\nBest performing model: {best_model.upper()}")
        print(f"Best MAPE: {comparison_df.loc[best_model, 'MAPE']:.2f}%")
        
        # Visualization of all forecasts
        plt.figure(figsize=(16, 10))
        
        # Plot actual data
        plt.plot(self.train_data.index, self.train_data['passengers'], 
                label='Training Data', color='blue', linewidth=2)
        plt.plot(self.test_data.index, self.test_data['passengers'], 
                label='Actual Test Data', color='black', linewidth=3)
        
        # Plot all forecasts
        colors = ['red', 'green', 'orange', 'purple', 'brown']
        for i, (model_name, forecast) in enumerate(self.forecasts.items()):
            if len(forecast) == len(self.test_data):
                plt.plot(self.test_data.index, forecast, 
                        label=f'{model_name.replace("_", " ").title()}', 
                        color=colors[i % len(colors)], 
                        linewidth=2, linestyle='--', alpha=0.8)
        
        plt.title('Passenger Traffic Forecasting - Model Comparison', 
                 fontsize=16, fontweight='bold')
        plt.xlabel('Date')
        plt.ylabel('Passengers (thousands)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return comparison_df


def main():
    """
    Main execution function
    """
    print("PASSENGER TRAFFIC FORECASTING PROJECT")
    print("="*50)
    
    # Initialize forecaster
    forecaster = PassengerTrafficForecaster()
    
    # Load and prepare data
    print("Loading sample airline passenger data...")
    data = forecaster.load_sample_data()
    forecaster.split_data(test_size=24)  # 2 years for testing
    
    # Execute all tasks
    print("\nExecuting forecasting pipeline...")
    
    # Task 1: Component Analysis
    decomposition = forecaster.analyze_components()
    
    # Task 2: Holt-Winters Model
    hw_model, hw_forecast = forecaster.apply_holt_winters()
    
    # Task 3: Operational Insights
    forecast_analysis = forecaster.interpret_results()
    
    # Task 4: Hybrid Approaches
    hybrid_forecasts = forecaster.hybrid_approaches()
    
    print("\n" + "="*60)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\nGenerated files:")
    print("- seasonal_decomposition.png: Trend and seasonal analysis")
    print("- monthly_patterns.png: Monthly traffic patterns")
    print("- holt_winters_forecast.png: Holt-Winters forecasting results")
    print("- model_comparison.png: Comparison of all forecasting models")
    
    return forecaster


if __name__ == "__main__":
    forecaster = main()