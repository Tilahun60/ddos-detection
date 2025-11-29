"""
Test script to check if data preprocessing works without TensorFlow
"""
import sys
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'

print("Testing data preprocessing (without TensorFlow)...")

try:
    from data_preprocessing import DataPreprocessor
    import pandas as pd
    
    print("[OK] Data preprocessing module imported successfully")
    
    # Test loading the dataset
    preprocessor = DataPreprocessor()
    print("\nTesting dataset loading...")
    df = preprocessor.load_data('dataset_sdn.csv')
    print(f"[OK] Dataset loaded: {df.shape}")
    
    print("\nTesting data cleaning...")
    df_clean = preprocessor.clean_data(df)
    print(f"[OK] Data cleaned: {df_clean.shape}")
    
    print("\nTesting data transformation...")
    X, y, feature_names = preprocessor.transform_data(df_clean, target_col='label')
    print(f"[OK] Data transformed: X={X.shape}, y={y.shape}")
    
    print("\n[OK] All preprocessing steps completed successfully!")
    print("\nThe error is only with TensorFlow (Deep Learning models).")
    print("Data preprocessing and ML models should work fine.")
    
except Exception as e:
    print(f"[ERROR] {e}")
    import traceback
    traceback.print_exc()
