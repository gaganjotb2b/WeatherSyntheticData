#!/usr/bin/env python3
"""
Environment Fix Script for Climate Time-Transformer
This script fixes numpy compatibility issues
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error in {description}: {e.stderr}")
        return False

def main():
    print("🔧 FIXING ENVIRONMENT FOR CLIMATE TIME-TRANSFORMER")
    print("=" * 60)
    
    # Step 1: Uninstall problematic packages
    print("\n📦 Step 1: Uninstalling problematic packages...")
    packages_to_remove = [
        "numpy",
        "scipy", 
        "scikit-learn",
        "tensorflow"
    ]
    
    for package in packages_to_remove:
        run_command(f"pip uninstall {package} -y", f"Uninstalling {package}")
    
    # Step 2: Install compatible versions
    print("\n📦 Step 2: Installing compatible versions...")
    
    # Install numpy first (compatible version)
    run_command("pip install numpy==1.21.6", "Installing numpy 1.21.6")
    
    # Install scipy (compatible with numpy 1.21.6)
    run_command("pip install scipy==1.8.1", "Installing scipy 1.8.1")
    
    # Install scikit-learn (compatible version)
    run_command("pip install scikit-learn==1.1.3", "Installing scikit-learn 1.1.3")
    
    # Install tensorflow (compatible version)
    run_command("pip install tensorflow==2.9.3", "Installing tensorflow 2.9.3")
    
    # Install other required packages
    other_packages = [
        "pandas>=1.3.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "joblib>=1.1.0"
    ]
    
    for package in other_packages:
        run_command(f"pip install {package}", f"Installing {package}")
    
    # Step 3: Verify installation
    print("\n🔍 Step 3: Verifying installation...")
    
    try:
        import numpy as np
        print(f"✅ NumPy version: {np.__version__}")
        
        import scipy
        print(f"✅ SciPy version: {scipy.__version__}")
        
        import sklearn
        print(f"✅ Scikit-learn version: {sklearn.__version__}")
        
        import tensorflow as tf
        print(f"✅ TensorFlow version: {tf.__version__}")
        
        print("\n🎉 Environment fixed successfully!")
        print("You can now run: python run_climate_experiment.py --model_type vae --epochs 20")
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Please try running the script again or manually install packages")

if __name__ == "__main__":
    main()
