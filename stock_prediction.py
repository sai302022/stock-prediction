"""
Stock Market Prediction Using LSTM Deep Learning
================================================

A comprehensive machine learning project that predicts stock prices using Long Short-Term Memory (LSTM)
neural networks. This implementation includes data collection, preprocessing, model training,
evaluation, and visualization with technical indicators.

Author: AI Assistant
Date: 2026
Version: 1.0.0

Features:
- Historical stock data download (yfinance)
- Data normalization with MinMaxScaler
- LSTM neural network architecture
- Technical indicators (MA50, MA200, RSI)
- Train/test split
- Model evaluation (RMSE, MAE)
- Visualization of predictions
- Model persistence (save/load)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import yfinance as yf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, LSTM, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import os
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')



class StockPricePredictor:
    """
    A comprehensive LSTM-based stock price prediction system.
    
    This class handles the complete pipeline from data collection to prediction,
    including preprocessing, model training, evaluation, and visualization.
    """
    
    def __init__(self, 
                 ticker: str = "AAPL",
                 lookback_days: int = 60,
                 train_test_split: float = 0.8,
                 model_save_path: str = "models/stock_model.h5"):
        """
        Initialize the Stock Price Predictor.
        
        Parameters:
        -----------
        ticker : str
            Stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'MSFT')
        lookback_days : int
            Number of past days to use for prediction (default: 60)
        train_test_split : float
            Proportion of data for training (default: 0.8)
        model_save_path : str
            Path to save the trained model
        """
        self.ticker = ticker
        self.lookback_days = lookback_days
        self.train_test_split = train_test_split
        self.model_save_path = model_save_path
        
        # Initialize scalers for different features
        self.price_scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        
        # Initialize data storage
        self.data = None
        self.train_data = None
        self.test_data = None
        self.model = None
        self.predictions = None
        self.actual_prices = None
        
        # Create directories if they don't exist
        os.makedirs("data", exist_ok=True)
        os.makedirs("models", exist_ok=True)
        os.makedirs("outputs", exist_ok=True)
        
        print(f"✓ StockPricePredictor initialized for {ticker}")
        print(f"  - Lookback period: {lookback_days} days")
        print(f"  - Train/Test split: {train_test_split*100:.0f}/{(1-train_test_split)*100:.0f}")
    
    def download_data(self, 
                      start_date: str = "2020-01-01",
                      end_date: str = None) -> pd.DataFrame:
        """
        Download historical stock data using yfinance.
        
        Parameters:
        -----------
        start_date : str
            Start date for data collection (default: 2020-01-01)
        end_date : str
            End date for data collection (default: today)
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with OHLCV data
        """
        print(f"\n📊 Downloading stock data for {self.ticker}...")
        
        try:
            # Download stock data
            self.data = yf.download(self.ticker, start=start_date, end=end_date, progress=False)
            
            if len(self.data) == 0:
                raise ValueError(f"No data found for {self.ticker}")
            
            print(f"✓ Downloaded {len(self.data)} records")
            print(f"  - Date range: {self.data.index[0].date()} to {self.data.index[-1].date()}")
            print(f"  - Columns: {list(self.data.columns)}")
            
            # Save raw data
            self.data.to_csv("data/raw_stock_data.csv")
            print("  - Raw data saved: data/raw_stock_data.csv")
            
            return self.data
            
        except Exception as e:
            print(f"✗ Error downloading data: {e}")
            raise
    
    def add_technical_indicators(self) -> pd.DataFrame:
        """
        Add technical indicators to the dataset.
        
        Technical Indicators:
        - MA50: 50-day Moving Average (short-term trend)
        - MA200: 200-day Moving Average (long-term trend)
        - RSI: Relative Strength Index (momentum indicator)
        
        Returns:
        --------
        pd.DataFrame
            DataFrame with added technical indicators
        """
        print(f"\n📈 Adding technical indicators...")
        
        # Calculate Moving Averages
        self.data['MA50'] = self.data['Close'].rolling(window=50).mean()
        self.data['MA200'] = self.data['Close'].rolling(window=200).mean()
        
        # Calculate RSI (Relative Strength Index)
        self.data['RSI'] = self._calculate_rsi(self.data['Close'], period=14)
        
        # Drop NaN values created by indicators
        self.data = self.data.dropna()
        
        print(f"✓ Technical indicators added:")
        print(f"  - MA50: 50-day Moving Average")
        print(f"  - MA200: 200-day Moving Average")
        print(f"  - RSI: Relative Strength Index (14-period)")
        print(f"  - Remaining records after handling NaN: {len(self.data)}")
        
        return self.data
    
    @staticmethod
    def _calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
        """
        Calculate Relative Strength Index (RSI).
        
        RSI = 100 - (100 / (1 + RS))
        where RS = Average Gain / Average Loss
        
        Parameters:
        -----------
        prices : pd.Series
            Series of closing prices
        period : int
            Period for RSI calculation (default: 14)
            
        Returns:
        --------
        pd.Series
            RSI values
        """
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def prepare_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for LSTM model training.
        
        Steps:
        1. Extract closing prices and features (MA50, MA200, RSI)
        2. Normalize prices and features separately
        3. Create sequences of lookback_days length
        4. Split into training and testing sets
        
        Returns:
        --------
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            (X_train, X_test, y_train, y_test)
        """
        print(f"\n🔄 Preparing data...")
        
        # Extract closing prices
        close_prices = self.data['Close'].values.reshape(-1, 1)
        
        # Extract features for enhanced predictions
        features = self.data[['MA50', 'MA200', 'RSI']].values
        
        # Normalize closing prices
        close_prices_normalized = self.price_scaler.fit_transform(close_prices)
        
        # Normalize features
        features_normalized = self.feature_scaler.fit_transform(features)
        
        # Combine normalized prices and features
        combined_data = np.hstack([close_prices_normalized, features_normalized])
        
        # Create sequences for LSTM
        X, y = [], []
        for i in range(len(combined_data) - self.lookback_days):
            X.append(combined_data[i:i + self.lookback_days])
            y.append(close_prices_normalized[i + self.lookback_days, 0])
        
        X, y = np.array(X), np.array(y)
        
        # Split into training and testing
        split_idx = int(len(X) * self.train_test_split)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        self.train_data = (X_train, y_train)
        self.test_data = (X_test, y_test)
        
        print(f"✓ Data prepared successfully:")
        print(f"  - Total sequences: {len(X)}")
        print(f"  - Training samples: {len(X_train)}")
        print(f"  - Testing samples: {len(X_test)}")
        print(f"  - Sequence length (lookback): {self.lookback_days}")
        print(f"  - Features per sequence: {X.shape[2]} (Price + MA50 + MA200 + RSI)")
        
        return X_train, X_test, y_train, y_test
    
    def build_lstm_model(self, 
                         units: List[int] = [128, 64],
                         dropout_rate: float = 0.2,
                         learning_rate: float = 0.001) -> Sequential:
        """
        Build LSTM neural network architecture.
        
        Architecture:
        1. LSTM layers with dropout for regularization
        2. Dense output layer for price regression
        3. Optimizer: Adam
        4. Loss: Mean Squared Error
        
        Parameters:
        -----------
        units : List[int]
            Number of units in each LSTM layer
        dropout_rate : float
            Dropout rate for regularization
        learning_rate : float
            Learning rate for optimizer
            
        Returns:
        --------
        Sequential
            Compiled Keras model
        """
        print(f"\n🏗️  Building LSTM model...")
        
        self.model = Sequential([
            # First LSTM layer
            LSTM(units=units[0], 
                 return_sequences=True, 
                 input_shape=(self.lookback_days, 4)),
            Dropout(dropout_rate),
            
            # Second LSTM layer
            LSTM(units=units[1],
                 return_sequences=False),
            Dropout(dropout_rate),
            
            # Dense layers
            Dense(units=64, activation='relu'),
            Dropout(dropout_rate),
            
            Dense(units=32, activation='relu'),
            Dropout(dropout_rate),
            
            # Output layer
            Dense(units=1, activation='linear')
        ])
        
        # Compile model
        self.model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )
        
        print(f"✓ LSTM model built successfully:")
        print(f"  - LSTM layer 1: {units[0]} units")
        print(f"  - LSTM layer 2: {units[1]} units")
        print(f"  - Dropout rate: {dropout_rate}")
        print(f"  - Loss function: Mean Squared Error (MSE)")
        print(f"  - Metric: Mean Absolute Error (MAE)")
        
        # Print model summary
        print("\n📋 Model Architecture:")
        self.model.summary()
        
        return self.model
    
    def train_model(self, 
                    X_train: np.ndarray, 
                    y_train: np.ndarray,
                    epochs: int = 50,
                    batch_size: int = 32,
                    validation_split: float = 0.1) -> Dict:
        """
        Train the LSTM model.
        
        Parameters:
        -----------
        X_train : np.ndarray
            Training input sequences
        y_train : np.ndarray
            Training target values
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size for training
        validation_split : float
            Proportion of training data for validation
            
        Returns:
        --------
        Dict
            Training history
        """
        print(f"\n🎯 Training model...")
        
        # Early stopping callback
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stop],
            verbose=1
        )
        
        print(f"\n✓ Model trained successfully:")
        print(f"  - Epochs completed: {len(history.history['loss'])}")
        print(f"  - Final training loss: {history.history['loss'][-1]:.6f}")
        print(f"  - Final validation loss: {history.history['val_loss'][-1]:.6f}")
        
        return history.history
    
    def evaluate_model(self, 
                      X_test: np.ndarray, 
                      y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model on test set.
        
        Metrics:
        - RMSE: Root Mean Squared Error
        - MAE: Mean Absolute Error
        - Mean Test Loss
        
        Parameters:
        -----------
        X_test : np.ndarray
            Testing input sequences
        y_test : np.ndarray
            Testing target values
            
        Returns:
        --------
        Dict[str, float]
            Evaluation metrics
        """
        print(f"\n📊 Evaluating model on test set...")
        
        # Make predictions on test set
        y_pred_normalized = self.model.predict(X_test)
        
        # Denormalize predictions and actual values
        y_pred = self.price_scaler.inverse_transform(y_pred_normalized)
        y_actual = self.price_scaler.inverse_transform(y_test.reshape(-1, 1))
        
        # Store for visualization
        self.predictions = y_pred.flatten()
        self.actual_prices = y_actual.flatten()
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
        mae = mean_absolute_error(y_actual, y_pred)
        mape = np.mean(np.abs((y_actual - y_pred) / y_actual)) * 100
        
        # Get model loss on test set
        test_loss, test_mae = self.model.evaluate(X_test, y_test, verbose=0)
        
        metrics = {
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'Test Loss': test_loss,
            'Test MAE': test_mae
        }
        
        print(f"✓ Evaluation metrics:")
        print(f"  - RMSE (Root Mean Squared Error): ${rmse:.2f}")
        print(f"  - MAE (Mean Absolute Error): ${mae:.2f}")
        print(f"  - MAPE (Mean Absolute Percentage Error): {mape:.2f}%")
        print(f"  - Test Loss (MSE): {test_loss:.6f}")
        print(f"  - Test MAE: {test_mae:.6f}")
        
        return metrics
    
    def save_model(self) -> str:
        """
        Save trained model to disk.
        
        Returns:
        --------
        str
            Path to saved model
        """
        try:
            self.model.save(self.model_save_path)
            print(f"\n💾 Model saved: {self.model_save_path}")
            return self.model_save_path
        except Exception as e:
            print(f"✗ Error saving model: {e}")
            raise
    
    def load_model(self) -> Sequential:
        """
        Load trained model from disk.
        
        Returns:
        --------
        Sequential
            Loaded Keras model
        """
        try:
            self.model = load_model(self.model_save_path)
            print(f"\n✓ Model loaded: {self.model_save_path}")
            return self.model
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            raise
    
    def predict_next_day(self, last_sequence: np.ndarray) -> Tuple[float, float]:
        """
        Predict the next day's closing price.
        
        Parameters:
        -----------
        last_sequence : np.ndarray
            Last lookback_days sequence from the data
            
        Returns:
        --------
        Tuple[float, float]
            (predicted_price, confidence_interval)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call build_lstm_model and train_model first.")
        
        # Add batch dimension
        last_sequence = last_sequence.reshape(1, *last_sequence.shape)
        
        # Predict
        prediction_normalized = self.model.predict(last_sequence, verbose=0)
        prediction = self.price_scaler.inverse_transform(prediction_normalized)[0][0]
        
        return prediction
    
    def visualize_results(self, save_path: str = "outputs/predictions.png") -> None:
        """
        Create comprehensive visualization of results.
        
        Includes:
        1. Actual vs Predicted prices
        2. Training and validation loss
        3. Technical indicators
        4. Prediction error distribution
        
        Parameters:
        -----------
        save_path : str
            Path to save the visualization
        """
        if self.predictions is None or self.actual_prices is None:
            print("✗ No predictions available. Run evaluate_model first.")
            return
        
        print(f"\n📉 Creating visualizations...")
        
        # Create figure with subplots
        fig = plt.figure(figsize=(16, 12))
        
        # Plot 1: Actual vs Predicted Prices
        ax1 = plt.subplot(2, 2, 1)
        days = np.arange(len(self.predictions))
        ax1.plot(days, self.actual_prices, label='Actual Price', color='blue', linewidth=2, marker='o', markersize=3)
        ax1.plot(days, self.predictions, label='Predicted Price', color='red', linewidth=2, marker='s', markersize=3)
        ax1.fill_between(days, self.actual_prices, self.predictions, alpha=0.2, color='gray')
        ax1.set_xlabel('Time Period', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Stock Price ($)', fontsize=11, fontweight='bold')
        ax1.set_title(f'{self.ticker} Stock Price Prediction - Actual vs Predicted', fontsize=12, fontweight='bold')
        ax1.legend(loc='best', fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Prediction Error
        ax2 = plt.subplot(2, 2, 2)
        errors = self.actual_prices - self.predictions
        ax2.scatter(days, errors, color='purple', alpha=0.6, s=30)
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=2)
        ax2.set_xlabel('Time Period', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Prediction Error (Actual - Predicted) ($)', fontsize=11, fontweight='bold')
        ax2.set_title('Prediction Error Over Time', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Actual vs Predicted Scatter
        ax3 = plt.subplot(2, 2, 3)
        ax3.scatter(self.actual_prices, self.predictions, alpha=0.5, color='green', s=50)
        # Perfect prediction line
        min_price = min(self.actual_prices.min(), self.predictions.min())
        max_price = max(self.actual_prices.max(), self.predictions.max())
        ax3.plot([min_price, max_price], [min_price, max_price], 'r--', lw=2, label='Perfect Prediction')
        ax3.set_xlabel('Actual Price ($)', fontsize=11, fontweight='bold')
        ax3.set_ylabel('Predicted Price ($)', fontsize=11, fontweight='bold')
        ax3.set_title('Actual vs Predicted Scatter Plot', fontsize=12, fontweight='bold')
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Error Distribution
        ax4 = plt.subplot(2, 2, 4)
        ax4.hist(errors, bins=30, color='orange', alpha=0.7, edgecolor='black')
        ax4.set_xlabel('Prediction Error ($)', fontsize=11, fontweight='bold')
        ax4.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax4.set_title('Distribution of Prediction Errors', fontsize=12, fontweight='bold')
        ax4.axvline(x=errors.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {errors.mean():.2f}')
        ax4.legend(fontsize=10)
        ax4.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualization saved: {save_path}")
        plt.close()
    
    def visualize_technical_indicators(self, save_path: str = "outputs/technical_indicators.png") -> None:
        """
        Visualize stock price with technical indicators.
        
        Parameters:
        -----------
        save_path : str
            Path to save the visualization
        """
        print(f"\n📈 Creating technical indicators visualization...")
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
        
        # Plot 1: Close Price with Moving Averages
        ax1.plot(self.data.index, self.data['Close'], label='Close Price', color='blue', linewidth=2)
        ax1.plot(self.data.index, self.data['MA50'], label='MA50 (50-day)', color='orange', linewidth=2, alpha=0.8)
        ax1.plot(self.data.index, self.data['MA200'], label='MA200 (200-day)', color='red', linewidth=2, alpha=0.8)
        ax1.fill_between(self.data.index, self.data['Close'], alpha=0.1, color='blue')
        ax1.set_xlabel('Date', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Price ($)', fontsize=11, fontweight='bold')
        ax1.set_title(f'{self.ticker} - Close Price with Moving Averages', fontsize=12, fontweight='bold')
        ax1.legend(loc='best', fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: RSI
        ax2.plot(self.data.index, self.data['RSI'], label='RSI (14)', color='darkgreen', linewidth=2)
        ax2.axhline(y=70, color='red', linestyle='--', linewidth=1.5, label='Overbought (70)')
        ax2.axhline(y=30, color='blue', linestyle='--', linewidth=1.5, label='Oversold (30)')
        ax2.fill_between(self.data.index, 30, 70, alpha=0.1, color='gray')
        ax2.set_xlabel('Date', fontsize=11, fontweight='bold')
        ax2.set_ylabel('RSI', fontsize=11, fontweight='bold')
        ax2.set_title('Relative Strength Index (RSI)', fontsize=12, fontweight='bold')
        ax2.set_ylim([0, 100])
        ax2.legend(loc='best', fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Technical indicators visualization saved: {save_path}")
        plt.close()
    
    def visualize_yearwise_performance(self, save_path: str = "outputs/yearwise_performance.png") -> None:
        """
        Create year-wise stock performance visualization showing increase/decrease.
        
        Parameters:
        -----------
        save_path : str
            Path to save the visualization
        """
        if self.data is None or len(self.data) == 0:
            print("✗ No data available. Run download_data first.")
            return
        
        print(f"\n📊 Creating year-wise performance graph...")
        
        try:
            # Make a copy to avoid modifying original data
            data_copy = self.data.copy()
            
            # Ensure index is datetime
            if not isinstance(data_copy.index, pd.DatetimeIndex):
                data_copy.index = pd.to_datetime(data_copy.index)
            
            # Extract year from index
            data_copy['Year'] = data_copy.index.year
            
            # Handle multi-level columns from yfinance
            # Get the 'Close' column - it might be ('Close', ticker) or just 'Close'
            close_column = None
            if isinstance(data_copy.columns, pd.MultiIndex):
                # Multi-level columns - find Close column
                close_cols = [col for col in data_copy.columns if col[0] == 'Close']
                if close_cols:
                    close_column = close_cols[0]
            else:
                # Single level columns
                if 'Close' in data_copy.columns:
                    close_column = 'Close'
            
            if close_column is None:
                raise ValueError(f"Could not find 'Close' column. Available columns: {data_copy.columns.tolist()}")
            
            # Group by year and calculate statistics
            yearly_data = data_copy.groupby('Year').agg({
                close_column: ['first', 'last', 'min', 'max']
            }).round(2)
            
            yearly_data.columns = ['Open_Price', 'Close_Price', 'Min_Price', 'Max_Price']
            yearly_data['Yearly_Change'] = yearly_data['Close_Price'] - yearly_data['Open_Price']
            yearly_data['Yearly_Return_%'] = (yearly_data['Yearly_Change'] / yearly_data['Open_Price'] * 100).round(2)
            
            # Create figure with subplots
            fig = plt.figure(figsize=(16, 10))
            
            # Plot 1: Year-wise Price Change (Absolute)
            ax1 = plt.subplot(2, 2, 1)
            colors = ['green' if x >= 0 else 'red' for x in yearly_data['Yearly_Change']]
            bars1 = ax1.bar(yearly_data.index, yearly_data['Yearly_Change'], color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
            ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
            ax1.set_xlabel('Year', fontsize=11, fontweight='bold')
            ax1.set_ylabel('Price Change ($)', fontsize=11, fontweight='bold')
            ax1.set_title(f'{self.ticker} - Year-wise Price Change (Absolute)', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3, axis='y')
            
            # Add value labels on bars
            for bar in bars1:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'${height:.2f}',
                        ha='center', va='bottom' if height >= 0 else 'top', fontsize=9, fontweight='bold')
            
            # Plot 2: Year-wise Return Percentage
            ax2 = plt.subplot(2, 2, 2)
            colors2 = ['green' if x >= 0 else 'red' for x in yearly_data['Yearly_Return_%']]
            bars2 = ax2.bar(yearly_data.index, yearly_data['Yearly_Return_%'], color=colors2, alpha=0.7, edgecolor='black', linewidth=1.5)
            ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
            ax2.set_xlabel('Year', fontsize=11, fontweight='bold')
            ax2.set_ylabel('Return Percentage (%)', fontsize=11, fontweight='bold')
            ax2.set_title(f'{self.ticker} - Year-wise Return Percentage', fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3, axis='y')
            
            # Add value labels on bars
            for bar in bars2:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}%',
                        ha='center', va='bottom' if height >= 0 else 'top', fontsize=9, fontweight='bold')
            
            # Plot 3: Year-wise Opening vs Closing Prices
            ax3 = plt.subplot(2, 2, 3)
            x = np.arange(len(yearly_data.index))
            width = 0.35
            bars3a = ax3.bar(x - width/2, yearly_data['Open_Price'], width, label='Opening Price', color='skyblue', alpha=0.8, edgecolor='black')
            bars3b = ax3.bar(x + width/2, yearly_data['Close_Price'], width, label='Closing Price', color='orange', alpha=0.8, edgecolor='black')
            ax3.set_xlabel('Year', fontsize=11, fontweight='bold')
            ax3.set_ylabel('Stock Price ($)', fontsize=11, fontweight='bold')
            ax3.set_title(f'{self.ticker} - Year-wise Opening vs Closing Prices', fontsize=12, fontweight='bold')
            ax3.set_xticks(x)
            ax3.set_xticklabels(yearly_data.index)
            ax3.legend(fontsize=10)
            ax3.grid(True, alpha=0.3, axis='y')
            
            # Plot 4: Year-wise Range (Min-Max)
            ax4 = plt.subplot(2, 2, 4)
            for i, year in enumerate(yearly_data.index):
                min_price = yearly_data.loc[year, 'Min_Price']
                max_price = yearly_data.loc[year, 'Max_Price']
                range_val = max_price - min_price
                ax4.bar(i, range_val, color='purple', alpha=0.6, edgecolor='black', linewidth=1.5)
                ax4.text(i, range_val, f'${range_val:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
            
            ax4.set_xlabel('Year', fontsize=11, fontweight='bold')
            ax4.set_ylabel('Price Range ($)', fontsize=11, fontweight='bold')
            ax4.set_title(f'{self.ticker} - Year-wise Price Range (Max - Min)', fontsize=12, fontweight='bold')
            ax4.set_xticks(range(len(yearly_data.index)))
            ax4.set_xticklabels(yearly_data.index)
            ax4.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Year-wise performance visualization saved: {save_path}")
            
            # Print yearly summary
            print(f"\n📈 Year-wise Summary for {self.ticker}:")
            print("─" * 100)
            print(yearly_data.to_string())
            print("─" * 100)
            
            plt.close()
            
        except Exception as e:
            print(f"✗ Error creating year-wise visualization: {e}")
            import traceback
            traceback.print_exc()
    
    def generate_report(self, metrics: Dict[str, float], save_path: str = "outputs/report.txt") -> None:
        """
        Generate a comprehensive prediction report.
        
        Parameters:
        -----------
        metrics : Dict[str, float]
            Evaluation metrics
        save_path : str
            Path to save the report
        """
        print(f"\n📝 Generating report...")
        
        report = f"""
{'='*80}
STOCK MARKET PREDICTION REPORT
{'='*80}

PROJECT INFORMATION
{'─'*80}
Ticker Symbol: {self.ticker}
Lookback Period: {self.lookback_days} days
Train/Test Split: {self.train_test_split*100:.0f}/{(1-self.train_test_split)*100:.0f}
Model Type: Long Short-Term Memory (LSTM) Neural Network

DATA INFORMATION
{'─'*80}
Total Data Points: {len(self.data)}
Date Range: {self.data.index[0].date()} to {self.data.index[-1].date()}
Training Samples: {len(self.train_data[0])}
Testing Samples: {len(self.test_data[0])}

TECHNICAL INDICATORS
{'─'*80}
✓ Moving Average 50-day (MA50)
✓ Moving Average 200-day (MA200)
✓ Relative Strength Index (RSI) - 14 period

MODEL ARCHITECTURE
{'─'*80}
Input Layer: LSTM(128, return_sequences=True)
  ↓ Dropout(0.2)
Hidden Layer: LSTM(64)
  ↓ Dropout(0.2)
Dense Layer 1: Dense(64, activation='relu')
  ↓ Dropout(0.2)
Dense Layer 2: Dense(32, activation='relu')
  ↓ Dropout(0.2)
Output Layer: Dense(1, activation='linear')

EVALUATION METRICS
{'─'*80}
Root Mean Squared Error (RMSE):     ${metrics.get('RMSE', 0):.2f}
Mean Absolute Error (MAE):          ${metrics.get('MAE', 0):.2f}
Mean Absolute Percentage Error:     {metrics.get('MAPE', 0):.2f}%
Test Loss (Mean Squared Error):     {metrics.get('Test Loss', 0):.6f}
Test MAE:                           {metrics.get('Test MAE', 0):.6f}

INTERPRETATION
{'─'*80}
- RMSE of ${metrics.get('RMSE', 0):.2f} means predictions deviate by ~${metrics.get('RMSE', 0):.2f} on average
- MAE of ${metrics.get('MAE', 0):.2f} represents average absolute prediction error
- MAPE of {metrics.get('MAPE', 0):.2f}% indicates percentage error relative to actual prices
- Lower values indicate better model performance

FILES GENERATED
{'─'*80}
✓ Model: {self.model_save_path}
✓ Raw Data: data/raw_stock_data.csv
✓ Prediction Plot: outputs/predictions.png
✓ Technical Indicators: outputs/technical_indicators.png
✓ Report: {save_path}

RECOMMENDATIONS
{'─'*80}
1. Monitor model performance with new data (retraining recommended quarterly)
2. Combine predictions with technical analysis for better trading decisions
3. Use MAPE to understand percentage-based prediction accuracy
4. Consider ensemble methods for improved robustness
5. Backtest strategies on historical data before live trading
6. Use predictions as one of multiple indicators, not as sole trading signal

DISCLAIMER
{'─'*80}
This model is for educational and research purposes only. Stock market predictions
are inherently uncertain and should not be used as sole basis for investment decisions.
Past performance does not guarantee future results. Please consult financial advisors
before making investment decisions.

{'='*80}
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*80}
        """
        
        with open(save_path, 'w') as f:
            f.write(report)
        
        print(f"✓ Report saved: {save_path}")
        
        # Also print to console
        print(report)


def main():
    """
    Main execution function demonstrating the complete workflow.
    
    Workflow:
    1. Initialize predictor
    2. Download historical data
    3. Add technical indicators
    4. Prepare data for training
    5. Build LSTM model
    6. Train model
    7. Evaluate on test set
    8. Visualize results
    9. Generate report
    """
    
    print("="*80)
    print("STOCK MARKET PREDICTION WITH LSTM - MAIN PIPELINE")
    print("="*80)
    
    # ====================
    # 1. INITIALIZATION
    # ====================
    predictor = StockPricePredictor(
        ticker="TSLA",
        lookback_days=60,
        train_test_split=0.8,
        model_save_path="models/stock_model.h5"
    )
    
    # ====================
    # 2. DATA COLLECTION
    # ====================
    predictor.download_data(
        start_date="2020-01-01",
        end_date=None  # Use today's date
    )
    
    # ====================
    # 3. ADD INDICATORS
    # ====================
    predictor.add_technical_indicators()
    
    # ====================
    # 4. PREPARE DATA
    # ====================
    X_train, X_test, y_train, y_test = predictor.prepare_data()
    
    # ====================
    # 5. BUILD MODEL
    # ====================
    predictor.build_lstm_model(
        units=[128, 64],
        dropout_rate=0.2,
        learning_rate=0.001
    )
    
    # ====================
    # 6. TRAIN MODEL
    # ====================
    history = predictor.train_model(
        X_train, y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.1
    )
    
    # ====================
    # 7. EVALUATE MODEL
    # ====================
    metrics = predictor.evaluate_model(X_test, y_test)
    
    # ====================
    # 8. SAVE MODEL
    # ====================
    predictor.save_model()
    
    # ====================
    # 9. VISUALIZE RESULTS
    # ====================
    predictor.visualize_results()
    predictor.visualize_technical_indicators()
    predictor.visualize_yearwise_performance()
    
    # ====================
    # 10. GENERATE REPORT
    # ====================
    predictor.generate_report(metrics)
    
    # ====================
    # 11. PREDICT NEXT DAY
    # ====================
    print("\n🔮 Making next day prediction...")
    last_sequence = X_test[-1]  # Last test sequence
    next_day_prediction = predictor.predict_next_day(last_sequence)
    print(f"✓ Predicted next day closing price: ${next_day_prediction:.2f}")
    
    print("\n" + "="*80)
    print("✓ Pipeline completed successfully!")
    print("="*80)


if __name__ == "__main__":
    main()
