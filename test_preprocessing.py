#!/usr/bin/env python3
"""
Test script for data preprocessing
"""

import numpy as np
import pandas as pd
from data_preprocessing import ClimateDataProcessor

def test_data_preprocessing():
    """Test the data preprocessing pipeline"""
    print("🧪 TESTING DATA PREPROCESSING")
    print("=" * 50)
    
    try:
        # Create processor
        processor = ClimateDataProcessor(seq_len=100, overlap=0.5)
        
        # Test Weather data loading
        print("1. Testing Weather data loading...")
        weather_data = processor.load_weather_data('datasets/Weather.csv')
        print(f"   ✅ Weather data shape: {weather_data.shape}")
        print(f"   ✅ Weather data type: {weather_data.dtype}")
        print(f"   ✅ Weather data range: [{weather_data.min():.3f}, {weather_data.max():.3f}]")
        
        # Test GreenhouseClimate data loading
        print("2. Testing GreenhouseClimate data loading...")
        greenhouse_data = processor.load_greenhouse_data('datasets/GreenhouseClimate.csv')
        print(f"   ✅ GreenhouseClimate data shape: {greenhouse_data.shape}")
        print(f"   ✅ GreenhouseClimate data type: {greenhouse_data.dtype}")
        print(f"   ✅ GreenhouseClimate data range: [{greenhouse_data.min():.3f}, {greenhouse_data.max():.3f}]")
        
        # Test data combination
        print("3. Testing data combination...")
        combined_data = processor.preprocess_combined_data(weather_data, greenhouse_data)
        print(f"   ✅ Combined data shape: {combined_data.shape}")
        print(f"   ✅ Combined data type: {combined_data.dtype}")
        print(f"   ✅ Combined data range: [{combined_data.min():.3f}, {combined_data.max():.3f}]")
        
        # Test data saving
        print("4. Testing data saving...")
        processor.save_processed_data(combined_data, 'test_climate_combined.npy')
        print("   ✅ Data saved successfully")
        
        # Test data loading
        print("5. Testing data loading...")
        loaded_data = processor.load_processed_data('test_climate_combined.npy')
        print(f"   ✅ Loaded data shape: {loaded_data.shape}")
        
        print("\n🎉 ALL TESTS PASSED!")
        print(f"Final dataset: {loaded_data.shape[0]} samples, {loaded_data.shape[1]} timesteps, {loaded_data.shape[2]} features")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_data_preprocessing()
