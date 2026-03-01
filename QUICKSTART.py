"""
QUICK START GUIDE - Stock Market Prediction with LSTM
=====================================================

This guide provides quick examples to get started immediately.
"""

print("""
================================================================================
                       STOCK PREDICTION QUICK START
================================================================================

OPTION 1: RUN WITH DEFAULT SETTINGS (EASIEST)
----------------------------------------------
Simply run: python stock_prediction.py

This will:
✓ Download AAPL stock data from 2020-2026
✓ Train an LSTM model on historical data
✓ Generate predictions and visualizations
✓ Display evaluation metrics

Expected output files:
┌── data/raw_stock_data.csv
├── models/stock_model.h5
├── outputs/predictions.png
└── outputs/technical_indicators.png


OPTION 2: PREDICT DIFFERENT STOCK
----------------------------------
Edit stock_prediction.py and change:
    predictor = StockPricePredictor(
        ticker="GOOGL",  # <- Change from AAPL to any symbol
    )

Popular stocks to try:
• AAPL - Apple Inc.
• GOOGL - Alphabet/Google
• MSFT - Microsoft  
• TSLA - Tesla
• AMZN - Amazon
• NVDA - NVIDIA
• META - Meta/Facebook
• NFLX - Netflix

Then run: python stock_prediction.py


OPTION 3: CUSTOMIZE MODEL PARAMETERS
-------------------------------------
Edit in stock_prediction.py main():

# Change lookback window
predictor = StockPricePredictor(
    ticker="AAPL",
    lookback_days=90,  # Use 90 days instead of 60
)

# Change model architecture
predictor.build_lstm_model(
    units=[256, 128],  # Larger network
    dropout_rate=0.3,  # More regularization
)

# Train longer
history = predictor.train_model(
    X_train, y_train,
    epochs=100,  # More epochs
    batch_size=16,  # Smaller batches
)


OPTION 4: USE MORE HISTORICAL DATA
-----------------------------------
For longer training periods:

predictor.download_data(
    start_date="2015-01-01",  # Earlier start
    end_date=None  # Today's date
)

This provides ~10 years of data for better model training.


QUICK REFERENCE: COMMON COMMANDS
=================================

1. Install dependencies:
   pip install -r requirements.txt

2. Run the model:
   python stock_prediction.py

3. View results:
   • outputs/predictions.png - Actual vs predicted prices
   • outputs/technical_indicators.png - MA and RSI indicators
   • data/raw_stock_data.csv - Downloaded stock data
   • models/stock_model.h5 - Trained model

4. Load and use trained model:
   from stock_prediction import StockPricePredictor
   predictor = StockPricePredictor()
   predictor.load_model()
   prediction = predictor.predict_next_day(last_sequence)


KEY PARAMETERS EXPLAINED
========================

lookback_days (60 default)
├─ 30: Fast but less context
├─ 60: Standard, good balance
├─ 90: More context, slower
└─ 120: Lots of context, much slower

LSTM layers
├─ [64, 32]: Small, quick training
├─ [128, 64]: Standard (default)
└─ [256, 128]: Large, powerful but slower

batch_size (32 default)
├─ 16: Slower but more stable
├─ 32: Standard balance
├─ 64: Faster but less stable
└─ 128: Very fast but risky

epochs (50 default)
├─ 20: Quick test
├─ 50: Standard training
└─ 100: Deep training

dropout_rate (0.2 default)
├─ 0.1: Less regularization (may overfit)
├─ 0.2: Standard regularization
└─ 0.3: Strong regularization (underfitting risk)


UNDERSTANDING THE OUTPUT
=======================

Model Statistics:
├─ RMSE: Dollar error (lower=better)
├─ MAE: Average error (lower=better)
└─ MAPE: Percentage error (lower=better)

If RMSE is $5:
→ Predictions deviate by ~$5 on average

If MAPE is 2%:
→ 2% average prediction error

Example interpretation:
Stock price $100
├─ RMSE $5 means ~$95-105 range
├─ MAE $4 average error
└─ MAPE 4% = $4 error per $100


TROUBLESHOOTING
===============

❌ "No module named 'tensorflow'"
✓ Install: pip install tensorflow

❌ "No data found for ticker"
✓ Check ticker spelling (use 'GOOGL' not 'GOOGLE')
✓ Try different date range

❌ Very poor predictions
✓ Use more historical data (earlier start_date)
✓ Train longer (increase epochs)
✓ Increase model size (more LSTM units)

❌ Out of memory error
✓ Reduce batch_size: 32 → 16
✓ Reduce LSTM units: [128,64] → [64,32]

❌ Training is too slow
✓ Increase batch_size: 32 → 64
✓ Reduce epochs: 50 → 25
✓ Use shorter lookback_days: 60 → 30


NEXT STEPS
==========

1. ✓ Run the default example
2. ✓ Try different stocks (GOOGL, MSFT, TSLA)
3. ✓ Experiment with parameters
4. ✓ Analyze the generated plots
5. ✓ Check metrics to understand performance
6. ✓ Deploy to production if needed

For production deployment:
- Retrain monthly with new data
- Monitor prediction errors
- Compare with baseline models
- Add risk management
- Combine with other indicators


LEARNING RESOURCES
==================

Understanding LSTM:
→ https://colah.github.io/posts/2015-08-Understanding-LSTMs/

Stock Market Basics:
→ https://www.investopedia.com/

TensorFlow Documentation:
→ https://www.tensorflow.org/

Time Series Forecasting:
→ https://www.tensorflow.org/tutorials/structured_data/time_series


LEGAL DISCLAIMER
================

⚠️  This model is for educational purposes only
⚠️  Past performance doesn't guarantee future results
⚠️  Don't use for live trading without proper risk management
⚠️  Consult financial advisors before investing
⚠️  The market is unpredictable - be cautious!


QUESTIONS & SUPPORT
===================

📖 Read the README.md for detailed documentation
📖 Check inline code comments for explanations
📖 Review the generated report.txt for full analytics

Questions about:
├─ Installation → See README.md
├─ Parameters → See config.py
├─ Code → Check comments in stock_prediction.py
└─ Results → See outputs/report.txt

Good luck! 🚀📊

================================================================================
""")

# Quick reference dictionary
QUICK_REFERENCE = {
    "stocks": {
        "AAPL": "Apple",
        "GOOGL": "Google",
        "MSFT": "Microsoft",
        "TSLA": "Tesla",
        "AMZN": "Amazon"
    },
    "model_presets": {
        "small": {"units": [64, 32], "epochs": 25},
        "medium": {"units": [128, 64], "epochs": 50},
        "large": {"units": [256, 128], "epochs": 100}
    },
    "common_errors": {
        "ImportError": "Install missing package with pip",
        "MemoryError": "Reduce batch_size or LSTM units",
        "NoDataFound": "Check ticker symbol spelling"
    }
}

if __name__ == "__main__":
    print("\n💡 Tip: Print this file for a quick reference!")
    print("   python QUICKSTART.py > quick_reference.txt")

        "LSTM_UNITS": 50,
        "DROPOUT_RATE": 0.3
    },
    "lightweight": {
        "description": "Minimal resources, fast execution",
        "EPOCHS": 20,
        "BATCH_SIZE": 32,
        "LSTM_UNITS": 30,
        "DROPOUT_RATE": 0.2
    },
    "production": {
        "description": "Suitable for real-world deployment",
        "EPOCHS": 75,
        "BATCH_SIZE": 32,
        "LSTM_UNITS": 64,
        "DROPOUT_RATE": 0.25
    }
}

# ============================================================================
# QUICK MODIFICATION EXAMPLES
# ============================================================================

MODIFICATION_EXAMPLES = {
    "change_stock": """
    # In stock_prediction.py, find Config class and change:
    Config.STOCK_SYMBOL = "MSFT"  # Change from "AAPL" to "MSFT"
    
    # Then run:
    # python stock_prediction.py
    """,
    
    "change_history_window": """
    # To use 90 days instead of 60:
    Config.LOOKBACK_WINDOW = 90
    """,
    
    "use_aggressive_params": """
    # In Config class:
    Config.EPOCHS = 100
    Config.BATCH_SIZE = 64
    Config.LSTM_UNITS = 100
    Config.DROPOUT_RATE = 0.1
    """,
    
    "use_more_data": """
    # To get more historical data:
    Config.START_DATE = "2010-01-01"  # Earlier start date
    Config.END_DATE = "2024-12-31"
    """,
    
    "adjust_train_test_split": """
    # To use 70% training, 30% testing:
    Config.TEST_SIZE = 0.3
    """
}

# ============================================================================
# EXPECTED OUTPUT FILES
# ============================================================================

OUTPUT_FILES = {
    "data/AAPL_data.csv": "Historical price data (OHLCV)",
    "models/AAPL_lstm_model.h5": "Trained neural network model",
    "outputs/training_history.png": "Loss and MAE curves",
    "outputs/actual_vs_predicted.png": "Price prediction accuracy",
    "outputs/stock_price_with_indicators.png": "Technical analysis chart",
    "outputs/rsi_indicator.png": "RSI momentum indicator"
}

# ============================================================================
# INTERPRETATION GUIDE
# ============================================================================

METRICS_GUIDE = """
RMSE (Root Mean Square Error):
- Typical range: $1-10 depending on stock price
- Lower is better
- Unit: USD (dollars)
- Example: RMSE $2.5 = average error of $2.50 per prediction

MAE (Mean Absolute Error):
- Typical range: $0.5-5 depending on stock price
- Lower is better
- Unit: USD (dollars)
- More interpretable than RMSE
- Example: MAE $1.8 = average error of $1.80 per prediction

MAPE (Mean Absolute Percentage Error):
- Percentage-based error
- Typical range: 1-5% for good models
- Lower is better
- Scale-independent (good for comparison)
- Example: MAPE 2.15% = average error of 2.15%

Good Performance Indicators:
- Test RMSE similar to Training RMSE (no overfitting)
- MAPE < 3% is considered excellent
- Test error < 5% of average stock price
"""

# ============================================================================
# TROUBLESHOOTING QUICK REFERENCE
# ============================================================================

TROUBLESHOOTING = {
    "ModuleNotFoundError": {
        "problem": "Missing package",
        "solution": "Run: pip install -r requirements.txt",
        "details": "Make sure you're in the project directory"
    },
    
    "No module named 'tensorflow'": {
        "problem": "TensorFlow not installed",
        "solution": "Run: pip install tensorflow==2.13.0",
        "details": "Requires 2-3 minutes to install"
    },
    
    "CUDA/GPU error": {
        "problem": "GPU not available",
        "solution": "CPU will be used automatically, no action needed",
        "details": "Training will be slower but still works"
    },
    
    "yfinance download fails": {
        "problem": "Stock data not available",
        "solution": "Check internet, try different date range or stock",
        "details": "Some stocks may have limited historical data"
    },
    
    "OutOfMemory error": {
        "problem": "Not enough RAM",
        "solution": "Reduce batch size: Config.BATCH_SIZE = 16",
        "details": "Smaller batch size uses less memory but is slower"
    },
    
    "Model converges to constant value": {
        "problem": "Learning rate too high",
        "solution": "In LSTMModel.build_model(), change: learning_rate=0.0005",
        "details": "Try lower learning rate for better convergence"
    }
}

# ============================================================================
# FILE PURPOSES
# ============================================================================

FILE_STRUCTURE = """
stock_prediction/
│
├── stock_prediction.py         # Main script - RUN THIS FILE
│   ├── Config                  # Configuration settings
│   ├── DataCollector          # Download stock data
│   ├── DataPreprocessor       # Normalize and prepare data
│   ├── LSTMModel              # Build and train model
│   ├── ModelEvaluator         # Calculate metrics
│   ├── TechnicalIndicators    # Calculate MA and RSI
│   ├── Visualizer             # Create plots
│   └── main()                 # Orchestrates everything
│
├── requirements.txt            # Python package dependencies
├── README.md                   # Complete documentation
├── QUICKSTART.py              # This file
│
├── data/                       # Input: Stock data (auto-created)
│   └── AAPL_data.csv
│
├── models/                     # Output: Trained models (auto-created)
│   └── AAPL_lstm_model.h5
│
└── outputs/                    # Output: Plots & visualizations (auto-created)
    ├── training_history.png
    ├── actual_vs_predicted.png
    ├── stock_price_with_indicators.png
    └── rsi_indicator.png
"""

# ============================================================================
# PRINTING THE GUIDE
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("STOCK MARKET PREDICTION - QUICK START GUIDE")
    print("=" * 70)
    
    print("\n📌 SETUP STEPS:")
    print(SETUP_STEPS)
    
    print("\n📊 AVAILABLE STOCKS:")
    for key, stock in QUICK_CONFIGS.items():
        print(f"  {stock['symbol']:<6} - {stock['name']:<30} ({stock['description']})")
    
    print("\n⚙️  PARAMETER PRESETS:")
    for preset, params in PARAMETER_PRESETS.items():
        print(f"  • {preset.upper()}: {params['description']}")
    
    print("\n📁 OUTPUT FILES:")
    for file, purpose in OUTPUT_FILES.items():
        print(f"  {file:<45} -> {purpose}")
    
    print("\n📈 EXPECTED METRICS (RMSE, MAE):")
    print(METRICS_GUIDE)
    
    print("\n" + "=" * 70)
    print("For full documentation, see README.md")
    print("=" * 70)
