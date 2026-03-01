"""
Complete Installation & Setup Guide
====================================

This guide provides step-by-step instructions for setting up the project
on Windows, macOS, and Linux.

Requirements:
- Python 3.8+
- pip (package manager)
- Internet connection
"""

import os
import subprocess
import sys

def check_python_version():
    """Check if Python version meets requirements."""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ required!")
        return False
    print("✓ Python version OK")
    return True


def check_pip():
    """Check if pip is installed."""
    try:
        from pip import __version__
        print(f"✓ pip version: {__version__}")
        return True
    except:
        print("❌ pip not found!")
        return False


def install_requirements():
    """Install required packages."""
    print("\n" + "="*70)
    print("INSTALLING DEPENDENCIES")
    print("="*70)
    
    requirements_file = "requirements.txt"
    
    if not os.path.exists(requirements_file):
        print(f"❌ {requirements_file} not found!")
        return False
    
    print(f"\nInstalling packages from {requirements_file}...")
    
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", 
            "-r", requirements_file
        ])
        print("\n✓ All packages installed successfully!")
        return True
    except Exception as e:
        print(f"\n❌ Installation failed: {e}")
        return False


def create_directories():
    """Create necessary directories."""
    directories = ["data", "models", "outputs"]
    
    print("\n" + "="*70)
    print("CREATING DIRECTORIES")
    print("="*70)
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✓ Created: {directory}/")
        else:
            print(f"→ Already exists: {directory}/")
    
    return True


def verify_installation():
    """Verify all packages are installed correctly."""
    print("\n" + "="*70)
    print("VERIFYING INSTALLATION")
    print("="*70)
    
    packages = [
        "numpy",
        "pandas",
        "sklearn",
        "matplotlib",
        "tensorflow",
        "yfinance"
    ]
    
    all_ok = True
    for package in packages:
        try:
            __import__(package if package != "sklearn" else "sklearn")
            print(f"✓ {package}: OK")
        except ImportError:
            print(f"❌ {package}: NOT INSTALLED")
            all_ok = False
    
    if all_ok:
        print("\n✓ All packages verified successfully!")
    else:
        print("\n❌ Some packages are missing. Run:")
        print("   pip install -r requirements.txt")
    
    return all_ok


def print_setup_instructions():
    """Print setup instructions based on platform."""
    
    system = os.environ.get('OS', 'Unix')
    
    print("\n" + "="*70)
    print("SETUP INSTRUCTIONS")
    print("="*70)
    
    instructions = """
WINDOWS:
--------
1. Open Command Prompt (Win+R → cmd)
2. Navigate to project: cd path\\to\\stock_prediction
3. Create virtual environment: python -m venv venv
4. Activate virtual environment: venv\\Scripts\\activate
5. Install dependencies: pip install -r requirements.txt
6. Run project: python stock_prediction.py

macOS/Linux:
------------
1. Open Terminal
2. Navigate to project: cd path/to/stock_prediction
3. Create virtual environment: python3 -m venv venv
4. Activate virtual environment: source venv/bin/activate
5. Install dependencies: pip install -r requirements.txt
6. Run project: python stock_prediction.py

Quick Start (all platforms):
----------------------------
$ python stock_prediction.py

This will automatically:
✓ Download AAPL stock data
✓ Train LSTM model
✓ Generate predictions
✓ Create visualizations

Advanced: Use Different Stock
-----------------------------
Edit stock_prediction.py and change:
    predictor = StockPricePredictor(ticker="GOOGL")

Then run: python stock_prediction.py
    """
    
    print(instructions)


def main():
    """Main setup function."""
    
    print("\n" + "="*70)
    print("STOCK MARKET PREDICTION - SETUP WIZARD")
    print("="*70)
    
    print("\n Step 1: Checking Python version...")
    if not check_python_version():
        print("\n❌ Please install Python 3.8 or higher!")
        return False
    
    print("\n Step 2: Checking pip...")
    if not check_pip():
        print("\n❌ Please install pip!")
        return False
    
    print("\n Step 3: Creating directories...")
    if not create_directories():
        return False
    
    print("\n Step 4: Installing dependencies...")
    if not install_requirements():
        return False
    
    print("\n Step 5: Verifying installation...")
    if not verify_installation():
        return False
    
    print("\n Step 6: Setup instructions...")
    print_setup_instructions()
    
    print("\n" + "="*70)
    print("✓ SETUP COMPLETE!")
    print("="*70)
    
    print("\n🚀 To start prediction, run:")
    print("   python stock_prediction.py")
    print("\n📊 To view quick start guide:")
    print("   python QUICKSTART.py")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

Step 3: Navigate to Project
  □ Open Command Prompt
  □ Type: cd C:\Users\DELL\OneDrive\Desktop\pro\stock_prediction
  □ Press Enter

Step 4: Create Virtual Environment
  □ Type: python -m venv venv
  □ Wait 1-2 minutes for creation

Step 5: Activate Virtual Environment
  □ Type: venv\\Scripts\\activate
  □ You should see (venv) at the start of the command line

Step 6: Upgrade pip
  □ Type: python -m pip install --upgrade pip
  □ Wait for completion

Step 7: Install Dependencies
  □ Type: pip install -r requirements.txt
  □ Wait 5-10 minutes for all packages to install
  □ Watch for any error messages
  □ Should end with "Successfully installed..."

Step 8: Verify Installation
  □ Type: python -c "import tensorflow; print(tensorflow.__version__)"
  □ Should print version like: 2.13.0

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PART 3: STEP-BY-STEP INSTALLATION (macOS)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Step 1: Install Python (using Homebrew)
  □ Install Homebrew: /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
  □ Type: brew install python@3.11
  □ Type: brew link python@3.11

Step 2: Verify Installation
  □ Open Terminal
  □ Type: python3 --version
  □ Type: pip3 --version

Step 3: Navigate to Project
  □ Open Terminal
  □ Type: cd ~/Desktop/pro/stock_prediction

Step 4: Create Virtual Environment
  □ Type: python3 -m venv venv

Step 5: Activate Virtual Environment
  □ Type: source venv/bin/activate
  □ You should see (venv) at the start of the prompt

Step 6: Upgrade pip
  □ Type: python3 -m pip install --upgrade pip

Step 7: Install Dependencies
  □ Type: pip install -r requirements.txt

Step 8: Verify Installation
  □ Type: python -c "import tensorflow; print(tensorflow.__version__)"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PART 4: STEP-BY-STEP INSTALLATION (Linux)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Step 1: Install Python and Dependencies
  □ Type: sudo apt update
  □ Type: sudo apt install python3 python3-pip python3-venv
  □ Type: python3 --version

Step 2: Navigate to Project
  □ Type: cd ~/Desktop/pro/stock_prediction

Step 3: Create Virtual Environment
  □ Type: python3 -m venv venv

Step 4: Activate Virtual Environment
  □ Type: source venv/bin/activate

Step 5: Upgrade pip
  □ Type: pip install --upgrade pip

Step 6: Install Dependencies
  □ Type: pip install -r requirements.txt

Step 7: Verify Installation
  □ Type: python -c "import tensorflow; print(tensorflow.__version__)"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PART 5: RUNNING THE PROJECT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Basic Run:
  □ Make sure virtual environment is activated: (venv) should be visible
  □ Type: python stock_prediction.py
  □ Watch the output for progress
  □ Wait 10-30 minutes depending on hardware

With Different Stock:
  □ Edit stock_prediction.py
  □ Find: Config.STOCK_SYMBOL = "AAPL"
  □ Change to: Config.STOCK_SYMBOL = "MSFT" (or any stock)
  □ Save file
  □ Run: python stock_prediction.py

Display Expected Output:
  ======================================================================
                STOCK MARKET PRICE PREDICTION
  ======================================================================
  
  STEP 1: DOWNLOADING HISTORICAL DATA
  ======================================================================
  ✓ Data downloaded successfully!
    Total records: 2516
  ...
  
  STEP 4: TRAINING MODEL
  ======================================================================
  Epoch 1/50
  ... training progress ...
  
  STEP 5: MODEL EVALUATION
  ======================================================================
  📊 TESTING SET METRICS:
    RMSE: $X.XX
    MAE:  $X.XX
  
  ✅ Model saved at: models/AAPL_lstm_model.h5
  ✅ All plots saved in: outputs/

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PART 6: TROUBLESHOOTING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Problem: "Python is not recognized"
Solution:
  1. Reinstall Python and CHECK "Add Python to PATH"
  2. Or manually add Python to PATH:
     - Search "Environment Variables" in Windows
     - Add Python directory to PATH
  3. Restart Command Prompt after adding to PATH

Problem: "ModuleNotFoundError"
Solution:
  1. Make sure virtual environment is activated: (venv)
  2. Reinstall requirements: pip install -r requirements.txt --force-reinstall
  3. Check internet connection

Problem: "No module named tensorflow"
Solution:
  1. pip install --upgrade tensorflow
  2. Wait for installation (5+ minutes)
  3. Check disk space (TensorFlow needs 2GB+)

Problem: "venv\\Scripts\\activate doesn't work"
Solution (Windows):
  1. Type: python -m venv venv
  2. Then: venv\\Scripts\\activate.bat
  3. Or: venv\\Scripts\\activate.ps1 (if using PowerShell)

Problem: "Permission Denied" (macOS/Linux)
Solution:
  1. Type: sudo pip install -r requirements.txt
  2. Or: pip install --user -r requirements.txt

Problem: "Out of Memory Error"
Solution:
  1. Close other applications
  2. Reduce batch size: Config.BATCH_SIZE = 16
  3. Use fewer epochs: Config.EPOCHS = 30

Problem: "Slow training on CPU"
Solution:
  • This is normal. Training LSTM on CPU takes 15-30 minutes
  • To speed up, consider GPU installation (advanced)
  • Or reduce LSTM_UNITS and EPOCHS

Problem: "yfinance download fails"
Solution:
  1. Check internet connection
  2. Try different date range or stock symbol
  3. Wait a few minutes and retry (yfinance has rate limits)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PART 7: AFTER SUCCESSFUL INSTALLATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Check Output Files:
  ✓ data/AAPL_data.csv         - Downloaded historical data
  ✓ models/AAPL_lstm_model.h5  - Trained neural network
  
  ✓ outputs/training_history.png        - Training curves
  ✓ outputs/actual_vs_predicted.png     - Prediction accuracy
  ✓ outputs/stock_price_with_indicators.png - Technical analysis
  ✓ outputs/rsi_indicator.png           - RSI momentum

Next Steps:
  1. Review the generated plots in outputs/ folder
  2. Review the metrics shown in console output
  3. Try different stocks by changing STOCK_SYMBOL
  4. Adjust parameters in Config class to improve performance
  5. Use inference.py to make predictions with trained models

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PART 8: USEFUL COMMANDS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Activate virtual environment:
  Windows:     venv\\Scripts\\activate
  macOS/Linux: source venv/bin/activate

Deactivate virtual environment:
  deactivate

Install specific package:
  pip install package_name

Upgrade package:
  pip install --upgrade package_name

List installed packages:
  pip list

Show all command line arguments:
  python stock_prediction.py --help

Update all packages:
  pip install --upgrade pip setuptools wheel

Run prediction for different stocks:
  Edit CONFIG_SYMBOL or use a loop script

See installed TensorFlow version:
  python -c "import tensorflow as tf; print(tf.__version__)"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

NEED HELP?
  1. Check README.md for detailed documentation
  2. Check QUICKSTART.py for quick reference
  3. Read inline code comments in stock_prediction.py
  4. Review error messages carefully - they usually indicate the problem
  5. Search error message online for solutions

Good luck! 🚀
"""

if __name__ == "__main__":
    print(INSTALLATION_GUIDE)
    
    # Also save key info
    print("\n" + "="*80)
    print("PROJECT LOCATION:")
    print("="*80)
    print("📁 C:\\Users\\DELL\\OneDrive\\Desktop\\pro\\stock_prediction\\")
    
    print("\n" + "="*80)
    print("FILES IN THIS PROJECT:")
    print("="*80)
    files = [
        ("stock_prediction.py", "Main script - RUN THIS"),
        ("requirements.txt", "Dependencies to install"),
        ("README.md", "Complete documentation"),
        ("QUICKSTART.py", "Quick reference guide"),
        ("SETUP.py", "This file - Installation guide"),
        ("config.py", "Configuration templates"),
        ("inference.py", "Use trained models for predictions"),
        ("data/", "Directory for data files"),
        ("models/", "Directory for trained models"),
        ("outputs/", "Directory for visualizations"),
    ]
    
    for filename, description in files:
        print(f"  • {filename:<25} - {description}")
    
    print("\n" + "="*80)
    print("QUICK START:")
    print("="*80)
    print("1. Navigate to project directory")
    print("2. Create virtual environment: python -m venv venv")
    print("3. Activate it: venv\\Scripts\\activate")
    print("4. Install packages: pip install -r requirements.txt")
    print("5. Run project: python stock_prediction.py")
