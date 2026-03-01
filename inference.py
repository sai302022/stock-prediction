"""
Model Inference Script - Using Trained Models for Predictions
==============================================================

This script demonstrates how to:
1. Load a trained LSTM model
2. Download latest stock data with technical indicators
3. Make price predictions for the next day
4. Generate trading signals
5. Visualize forecasts

Usage:
    python inference.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf
from tensorflow.keras.models import load_model
from tensorflow.keras.metrics import MeanSquaredError
import os
import warnings
warnings.filterwarnings('ignore')


class StockModelInference:
    """Load and use trained stock prediction models."""
    
    def __init__(self, 
                 model_path: str = "models/stock_model.h5",
                 ticker: str = "AAPL",
                 lookback_days: int = 60):
        """
        Initialize the inference engine.
        
        Parameters:
        -----------
        model_path : str
            Path to the trained model
        ticker : str
            Stock ticker symbol  
        lookback_days : int
            Lookback period used in training
        """
        self.ticker = ticker
        self.lookback_days = lookback_days
        self.model_path = model_path
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        
        # Load model
        try:
            custom_objects = {'mse': MeanSquaredError()}
            self.model = load_model(model_path, custom_objects=custom_objects)
            print(f"[OK] Model loaded: {model_path}")
        except Exception as e:
            print(f"[FAIL] Error loading model: {e}")
            raise
    
    def get_latest_data(self, days: int = 500) -> pd.DataFrame:
        """Download latest stock data."""
        print(f"\n[DOWNLOAD] Downloading latest data for {self.ticker}...")
        data = yf.download(self.ticker, period=f"{days}d", progress=False)
        print(f"[OK] Downloaded {len(data)} records")
        return data
    
    def add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add MA50, MA200, and RSI technical indicators."""
        print(f"\n[INDICATORS] Adding technical indicators...")
        
        # Calculate Moving Averages
        data['MA50'] = data['Close'].rolling(window=50).mean()
        data['MA200'] = data['Close'].rolling(window=200).mean()
        
        # Calculate RSI (14-period)
        data['RSI'] = self._calculate_rsi(data['Close'], period=14)
        
        # Drop NaN values
        data = data.dropna()
        
        print(f"[OK] Technical indicators added (MA50, MA200, RSI)")
        return data
    
    @staticmethod
    def _calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Relative Strength Index (RSI)."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def prepare_features(self, data: pd.DataFrame, lookback: int = 60) -> np.ndarray:
        """Prepare features: Close, MA50, MA200, RSI."""
        print(f"\n[PREP] Preparing features...")
        
        # Extract features
        features = data[['Close', 'MA50', 'MA200', 'RSI']].values
        
        # Normalize features
        features_normalized = self.feature_scaler.fit_transform(features)
        
        print(f"[OK] Features prepared and normalized")
        return features_normalized
    
    def prepare_sequence(self, features_normalized: np.ndarray, lookback: int = 60) -> np.ndarray:
        """Prepare sequence for LSTM input."""
        if len(features_normalized) < lookback:
            raise ValueError(f"Need at least {lookback} data points, got {len(features_normalized)}")
        
        # Get last lookback_days
        sequence = features_normalized[-lookback:].reshape(1, lookback, 4)
        return sequence
    
    def denormalize_prediction(self, pred_normalized: float, features_last: np.ndarray) -> float:
        """Denormalize prediction back to actual price."""
        # Create a full feature array for denormalization (use last known values for other features)
        pred_array = np.array([[pred_normalized, features_last[-1, 1], features_last[-1, 2], features_last[-1, 3]]])
        pred_actual = self.feature_scaler.inverse_transform(pred_array)[0][0]
        return pred_actual
    
    def predict_next_day(self, latest_data: pd.DataFrame) -> dict:
        """Predict next day's closing price."""
        print(f"\n[PREDICT] Predicting next day price...")
        
        # Prepare features
        features_norm = self.prepare_features(latest_data, self.lookback_days)
        
        # Create sequence
        sequence = self.prepare_sequence(features_norm, self.lookback_days)
        
        # Make prediction (output is already Close price)
        prediction_raw = self.model.predict(sequence, verbose=0)[0][0]
        
        # Denormalize to get actual price
        prediction_actual = self.denormalize_prediction(prediction_raw, features_norm)
        
        current_price = latest_data['Close'].values[-1].item() if hasattr(latest_data['Close'].values[-1], 'item') else float(latest_data['Close'].values[-1])
        change = prediction_actual - current_price
        pct_change = (change / current_price) * 100
        
        print(f"[OK] Prediction complete:")
        print(f"  Current price: ${current_price:.2f}")
        print(f"  Predicted price: ${prediction_actual:.2f}")
        print(f"  Expected change: ${change:.2f} ({pct_change:+.2f}%)")
        
        return {
            'current': current_price,
            'predicted': prediction_actual,
            'change': change,
            'pct_change': pct_change
        }
    
    def predict_next_n_days(self, latest_data: pd.DataFrame, n_days: int = 5) -> np.ndarray:
        """Predict next N days iteratively."""
        print(f"\n[PREDICT] Predicting next {n_days} days...")
        
        features_norm = self.prepare_features(latest_data, self.lookback_days)
        current_sequence = features_norm[-self.lookback_days:].copy()
        
        predictions = []
        current_price = latest_data['Close'].values[-1].item() if hasattr(latest_data['Close'].values[-1], 'item') else float(latest_data['Close'].values[-1])
        
        for i in range(n_days):
            # Reshape for prediction
            seq = current_sequence.reshape(1, self.lookback_days, 4)
            
            # Predict next day
            pred_norm = self.model.predict(seq, verbose=0)[0][0]
            
            # Denormalize
            pred_actual = self.denormalize_prediction(pred_norm, current_sequence)
            
            predictions.append(pred_actual)
            change = pred_actual - current_price
            print(f"  Day {i+1}: ${pred_actual:.2f} ({change:+.2f})")
            
            # Update sequence for next iteration
            new_features = np.array([pred_norm, current_sequence[-1, 1], 
                                     current_sequence[-1, 2], current_sequence[-1, 3]])
            current_sequence = np.vstack([current_sequence[1:], new_features])
        
        return np.array(predictions)
    
    def generate_trading_signal(self, prediction: float, current_price: float, threshold: float = 0.02) -> str:
        """Generate trading signal based on prediction."""
        pct_change = (prediction - current_price) / current_price
        
        if pct_change > threshold:
            return "[BUY]"
        elif pct_change < -threshold:
            return "[SELL]"
        else:
            return "[HOLD]"
    
    def visualize_forecast(self, latest_data: pd.DataFrame, forecast: np.ndarray, 
                          save_path: str = "outputs/forecast.png"):
        """Visualize historical and forecasted prices."""
        print(f"\n[VISUALIZE] Creating forecast visualization...")
        
        # Get historical prices
        historical_prices = latest_data['Close'].values[-90:]  # Last 90 days
        dates = pd.date_range(end=latest_data.index[-1], periods=len(historical_prices))
        
        # Create forecast dates
        forecast_dates = pd.date_range(start=latest_data.index[-1] + pd.Timedelta(days=1), periods=len(forecast))
        
        # Create figure
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Plot historical
        ax.plot(dates, historical_prices, 'b-', linewidth=2, label='Historical Price', marker='o', markersize=4)
        
        # Plot forecast
        ax.plot(forecast_dates, forecast, 'r--', linewidth=2, label='Forecast', marker='s', markersize=6)
        
        # Add current price point
        ax.scatter([latest_data.index[-1]], [historical_prices[-1]], color='green', s=200, marker='*', 
                  label='Current Price', zorder=5)
        
        # Formatting
        ax.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax.set_ylabel('Price ($)', fontsize=12, fontweight='bold')
        ax.set_title(f'{self.ticker} - Stock Price Forecast', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Visualization saved: {save_path}")
        plt.close()


def main():
    """Main inference example."""
    
    print("="*70)
    print("STOCK PRICE PREDICTION - MODEL INFERENCE")
    print("="*70)
    
    # Initialize inference
    inference = StockModelInference(
        model_path="models/stock_model.h5",
        ticker="AAPL",
        lookback_days=60
    )
    
    # Get latest data and add technical indicators
    latest_data = inference.get_latest_data(days=500)
    latest_data = inference.add_technical_indicators(latest_data)
    
    # Predict next day
    next_day = inference.predict_next_day(latest_data)
    
    # Generate trading signal
    signal = inference.generate_trading_signal(next_day['predicted'], next_day['current'])
    print(f"\n  Trading Signal: {signal}")
    
    # Predict next 5 days
    forecast = inference.predict_next_n_days(latest_data, n_days=5)
    
    # Visualize
    inference.visualize_forecast(latest_data, forecast)
    
    print("\n" + "="*70)
    print("[OK] Inference complete!")
    print("="*70)


if __name__ == "__main__":
    main()

