"""
Configuration Module for Stock Market Prediction Project

This module contains all configurable parameters for the stock prediction system.
Modify these settings to customize the model behavior and data collection.

Author: AI Assistant
Date: 2026
"""

# ==============================================================================
# DATA CONFIGURATION
# ==============================================================================

class DataConfig:
    """Configuration for data collection and preprocessing."""
    
    # Stock symbol to predict
    STOCK_SYMBOL = "AAPL"  # Change to any ticker: GOOGL, MSFT, TSLA, AMZN, etc.
    
    # Date range for historical data
    START_DATE = "2020-01-01"   # Start of historical data
    END_DATE = None              # None = today's date
    
    # Data preprocessing
    LOOKBACK_DAYS = 60          # Use past 60 days for prediction
    TRAIN_TEST_SPLIT = 0.8      # 80% training, 20% testing
    NORMALIZATION_RANGE = (0, 1)  # MinMaxScaler range


# ==============================================================================
# MODEL CONFIGURATION
# ==============================================================================

class ModelConfig:
    """Configuration for LSTM model architecture and training."""
    
    # LSTM Architecture
    LSTM_UNITS_1 = 128          # First LSTM layer units
    LSTM_UNITS_2 = 64           # Second LSTM layer units
    DROPOUT_RATE = 0.2          # Dropout for regularization
    DENSE_UNITS_1 = 64          # First dense layer
    DENSE_UNITS_2 = 32          # Second dense layer
    
    # Training Parameters
    EPOCHS = 50                  # Number of training epochs
    BATCH_SIZE = 32             # Batch size for training
    VALIDATION_SPLIT = 0.1      # Validation set during training
    LEARNING_RATE = 0.001       # Adam optimizer learning rate
    
    # Early Stopping
    EARLY_STOPPING = True        # Enable early stopping
    EARLY_STOP_PATIENCE = 5     # Patience for early stopping
    
    # Loss Function
    LOSS_FUNCTION = 'mse'        # Mean Squared Error
    METRICS = ['mae']            # Metrics to track


# ==============================================================================
# TECHNICAL INDICATORS CONFIGURATION
# ==============================================================================

class IndicatorConfig:
    """Configuration for technical indicators."""
    
    # Moving Averages
    MA_WINDOWS = [50, 200]       # 50-day and 200-day MAs
    
    # RSI (Relative Strength Index)
    RSI_PERIOD = 14             # RSI calculation period
    RSI_OVERBOUGHT = 70         # Overbought threshold
    RSI_OVERSOLD = 30           # Oversold threshold


# ==============================================================================
# VISUALIZATION CONFIGURATION
# ==============================================================================

class VisualizationConfig:
    """Configuration for plots and visualizations."""
    
    # Plot settings
    FIGURE_DPI = 300            # Resolution of saved images
    FIGURE_SIZE_DEFAULT = (14, 8)  # Default figure size
    
    # Color scheme
    COLOR_ACTUAL = 'blue'        # Actual price color
    COLOR_PREDICTED = 'red'      # Predicted price color
    COLOR_MA50 = 'orange'        # MA50 color
    COLOR_MA200 = 'red'          # MA200 color
    COLOR_RSI = 'darkgreen'      # RSI color
    
    # Line styles
    LINE_ACTUAL = '-'            # Solid line for actual
    LINE_PREDICTED = '-'         # Solid line for predicted
    LINE_MA = '--'               # Dashed line for MAs
    
    # Transparency
    ALPHA_DEFAULT = 0.8          # Default transparency
    ALPHA_FILL = 0.1             # Fill transparency


# ==============================================================================
# PATH CONFIGURATION
# ==============================================================================

class PathConfig:
    """Configuration for directories and file paths."""
    
    # Directories
    DATA_DIR = "data"            # Downloaded data storage
    MODELS_DIR = "models"        # Trained models storage
    OUTPUTS_DIR = "outputs"      # Visualizations storage
    
    # File naming
    RAW_DATA_FILE = "raw_stock_data.csv"
    MODEL_FILE = "stock_model.h5"
    REPORT_FILE = "report.txt"
    PREDICTIONS_FILE = "predictions.png"
    INDICATORS_FILE = "technical_indicators.png"


# ==============================================================================
# EVALUATION CONFIGURATION
# ==============================================================================

class EvaluationConfig:
    """Configuration for model evaluation."""
    
    # Test set visualization
    TEST_PLOT_SIZE = 100         # Number of recent predictions to plot
    
    # Metrics to calculate
    CALCULATE_RMSE = True        # Root Mean Squared Error
    CALCULATE_MAE = True         # Mean Absolute Error
    CALCULATE_MAPE = True        # Mean Absolute Percentage Error


# ==============================================================================
# COMBINED CONFIGURATION CLASS
# ==============================================================================

class Config:
    """Master configuration combining all settings."""
    
    # Data settings
    STOCK_SYMBOL = DataConfig.STOCK_SYMBOL
    START_DATE = DataConfig.START_DATE
    END_DATE = DataConfig.END_DATE
    LOOKBACK_DAYS = DataConfig.LOOKBACK_DAYS
    TRAIN_TEST_SPLIT = DataConfig.TRAIN_TEST_SPLIT
    
    # Model settings
    LSTM_UNITS = [ModelConfig.LSTM_UNITS_1, ModelConfig.LSTM_UNITS_2]
    DROPOUT_RATE = ModelConfig.DROPOUT_RATE
    EPOCHS = ModelConfig.EPOCHS
    BATCH_SIZE = ModelConfig.BATCH_SIZE
    LEARNING_RATE = ModelConfig.LEARNING_RATE
    
    # Indicators
    MA_WINDOWS = IndicatorConfig.MA_WINDOWS
    RSI_PERIOD = IndicatorConfig.RSI_PERIOD
    
    # Paths
    DATA_DIR = PathConfig.DATA_DIR
    MODELS_DIR = PathConfig.MODELS_DIR
    OUTPUTS_DIR = PathConfig.OUTPUTS_DIR
    
    @classmethod
    def print_config(cls):
        """Print current configuration."""
        print("="*70)
        print("CURRENT CONFIGURATION")
        print("="*70)
        print(f"\nData Configuration:")
        print(f"  Stock Symbol: {cls.STOCK_SYMBOL}")
        print(f"  Start Date: {cls.START_DATE}")
        print(f"  Lookback Days: {cls.LOOKBACK_DAYS}")
        print(f"  Train/Test Split: {cls.TRAIN_TEST_SPLIT*100:.0f}/{(1-cls.TRAIN_TEST_SPLIT)*100:.0f}")
        
        print(f"\nModel Configuration:")
        print(f"  LSTM Units: {cls.LSTM_UNITS}")
        print(f"  Dropout Rate: {cls.DROPOUT_RATE}")
        print(f"  Epochs: {cls.EPOCHS}")
        print(f"  Batch Size: {cls.BATCH_SIZE}")
        print(f"  Learning Rate: {cls.LEARNING_RATE}")
        
        print(f"\nTechnical Indicators:")
        print(f"  MA Windows: {cls.MA_WINDOWS}")
        print(f"  RSI Period: {cls.RSI_PERIOD}")
        
        print(f"\nPaths:")
        print(f"  Data Directory: {cls.DATA_DIR}")
        print(f"  Models Directory: {cls.MODELS_DIR}")
        print(f"  Outputs Directory: {cls.OUTPUTS_DIR}")
        print("="*70)


# ==============================================================================
# USAGE EXAMPLES
# ==============================================================================

"""
CUSTOMIZATION EXAMPLES:

1. Change Stock Symbol:
   Config.STOCK_SYMBOL = "GOOGL"

2. Use More Training Data:
   Config.START_DATE = "2015-01-01"

3. Increase Model Capacity:
   Config.LSTM_UNITS = [256, 128]
   Config.EPOCHS = 100

4. Faster Training with Fewer Epochs:
   Config.EPOCHS = 20
   Config.BATCH_SIZE = 64

5. Longer Prediction Window:
   Config.LOOKBACK_DAYS = 120

6. Print Current Configuration:
   Config.print_config()
"""

if __name__ == "__main__":
    # Display current configuration
    Config.print_config()
# Prevents overfitting by randomly dropping neurons
# 0.2 = 20% dropout (standard)
# 0.1 = light regularization (may overfit)
# 0.3+ = strong regularization (may underfit)
DROPOUT_RATE = 0.2

# Dense layer units before output
# Typical range: 10-50
DENSE_UNITS = 25

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

# Number of training epochs
# Higher: Better but slower (may overfit)
# Lower: Faster but may underfit
# Typical range: 20-100
EPOCHS = 50

# Batch size for gradient descent
# Higher: Faster but less stable
# Lower: More stable but slower
# Typical values: 16, 32, 64
BATCH_SIZE = 32

# Learning rate (optimizer: Adam)
# Standard: 0.001
# Higher (e.g., 0.01): Faster convergence but may overshoot
# Lower (e.g., 0.0001): Slower but more stable
LEARNING_RATE = 0.001

# ============================================================================
# OUTPUT DIRECTORIES
# ============================================================================

DATA_DIR = "data"
MODEL_DIR = "models"
OUTPUT_DIR = "outputs"

# ============================================================================
# PRESET CONFIGURATIONS
# ============================================================================

PRESETS = {
    "quick_test": {
        "description": "Fast training for testing",
        "EPOCHS": 10,
        "BATCH_SIZE": 32,
        "LSTM_UNITS": 30,
        "DROPOUT_RATE": 0.2,
    },
    
    "balanced": {
        "description": "Good balance of speed and accuracy",
        "EPOCHS": 50,
        "BATCH_SIZE": 32,
        "LSTM_UNITS": 50,
        "DROPOUT_RATE": 0.2,
    },
    
    "production": {
        "description": "For real-world deployment",
        "EPOCHS": 75,
        "BATCH_SIZE": 32,
        "LSTM_UNITS": 64,
        "DROPOUT_RATE": 0.25,
    },
    
    "deep_learning": {
        "description": "Complex model for better accuracy",
        "EPOCHS": 100,
        "BATCH_SIZE": 16,
        "LSTM_UNITS": 100,
        "DROPOUT_RATE": 0.3,
    },
    
    "lightweight": {
        "description": "Minimal resources required",
        "EPOCHS": 20,
        "BATCH_SIZE": 64,
        "LSTM_UNITS": 30,
        "DROPOUT_RATE": 0.15,
    }
}

# ============================================================================
# STOCK PRESETS (Popular Stocks)
# ============================================================================

STOCK_PRESETS = {
    "tech": {
        "AAPL": "Apple Inc.",
        "MSFT": "Microsoft",
        "GOOGL": "Alphabet/Google",
        "NVDA": "NVIDIA",
        "META": "Meta (Facebook)",
    },
    
    "mega_cap": {
        "AAPL": "Apple",
        "MSFT": "Microsoft", 
        "GOOGL": "Google",
        "AMZN": "Amazon",
        "TSLA": "Tesla",
    },
    
    "indices": {
        "^GSPC": "S&P 500",
        "^IXIC": "NASDAQ",
        "^FTSE": "FTSE 100",
    }
}

# ============================================================================
# HELPER FUNCTION
# ============================================================================

def get_preset(preset_name):
    """
    Get configuration preset by name.
    
    Usage:
        config = get_preset("production")
    """
    if preset_name not in PRESETS:
        print(f"Available presets: {list(PRESETS.keys())}")
        return None
    
    preset = PRESETS[preset_name]
    print(f"Using preset: {preset_name}")
    print(f"Description: {preset['description']}")
    
    return preset


def apply_preset(preset_name):
    """
    Apply a preset configuration globally.
    """
    preset = get_preset(preset_name)
    if preset:
        globals().update(preset)
        return True
    return False


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    print("Configuration File for Stock Prediction Project")
    print("=" * 50)
    print(f"\nCurrent Settings:")
    print(f"  Stock Symbol: {STOCK_SYMBOL}")
    print(f"  Lookback Window: {LOOKBACK_WINDOW} days")
    print(f"  Epochs: {EPOCHS}")
    print(f"  LSTM Units: {LSTM_UNITS}")
    print(f"  Dropout Rate: {DROPOUT_RATE}")
    print(f"  Batch Size: {BATCH_SIZE}")
    
    print(f"\nAvailable Presets:")
    for name, config in PRESETS.items():
        print(f"  • {name}: {config['description']}")
    
    print(f"\nTo use a preset, modify stock_prediction.py:")
    print(f"  from config import get_preset")
    print(f"  config = get_preset('production')")
    print(f"  # Then apply to Config class")
