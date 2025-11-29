"""
ML Models Only - Runs without TensorFlow
Use this if TensorFlow installation is causing issues
"""

import sys
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from data_preprocessing import DataPreprocessor
from feature_selection import PearsonFeatureSelector
from ml_models import MLModels

def main():
    print("=" * 80)
    print("ENHANCED DDOS ATTACK DETECTION - ML MODELS ONLY")
    print("(Running without Deep Learning models)")
    print("=" * 80)
    
    # Configuration
    DATA_PATH = 'dataset_sdn.csv'
    TARGET_COL = 'label'
    N_FEATURES = 19  # As per thesis: 19 features selected from 23
    
    # Check if dataset exists
    if not os.path.exists(DATA_PATH):
        print(f"\nERROR: Dataset file '{DATA_PATH}' not found!")
        return
    
    # ============================================================================
    # STEP 1: DATA PREPROCESSING
    # ============================================================================
    print("\n" + "=" * 80)
    print("STEP 1: DATA PREPROCESSING")
    print("=" * 80)
    
    preprocessor = DataPreprocessor()
    X, y, feature_names = preprocessor.preprocess_pipeline(DATA_PATH, TARGET_COL)
    
    # ============================================================================
    # STEP 2: FEATURE SELECTION
    # ============================================================================
    print("\n" + "=" * 80)
    print("STEP 2: FEATURE SELECTION (Pearson Correlation)")
    print("=" * 80)
    
    feature_selector = PearsonFeatureSelector(threshold=0.95)
    X_selected = feature_selector.select_features(X, target=y, n_features=N_FEATURES)
    
    # Visualize correlation matrix
    try:
        feature_selector.visualize_correlation(X, save_path='correlation_matrix.png')
    except:
        print("Note: Could not save correlation matrix visualization")
    
    print(f"\nSelected {len(feature_selector.selected_features)} features")
    
    # ============================================================================
    # STEP 3: TRAIN-TEST SPLIT
    # ============================================================================
    print("\n" + "=" * 80)
    print("STEP 3: TRAIN-TEST SPLIT")
    print("=" * 80)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # ============================================================================
    # STEP 4: MACHINE LEARNING MODELS
    # ============================================================================
    print("\n" + "=" * 80)
    print("STEP 4: MACHINE LEARNING MODELS")
    print("=" * 80)
    
    ml_models = MLModels()
    ml_results_df, ml_results = ml_models.train_and_evaluate(
        X_train, y_train, X_test, y_test
    )
    
    # Save ML results
    ml_results_df.to_csv('ml_models_results.csv', index=False)
    print("\nResults saved to: ml_models_results.csv")
    
    # Get best ML model
    best_ml_name, best_ml_result = ml_models.get_best_model()
    print(f"\nBest ML Model: {best_ml_name}")
    print(f"  Accuracy: {best_ml_result['accuracy']*100:.2f}%")
    print(f"  Precision: {best_ml_result['precision']*100:.2f}%")
    print(f"  Recall: {best_ml_result['recall']*100:.2f}%")
    print(f"  F1-score: {best_ml_result['f1']*100:.2f}%")
    
    print("\n" + "=" * 80)
    print("ML MODELS COMPLETE!")
    print("=" * 80)
    print("\nNote: Deep Learning models require TensorFlow.")
    print("To run DL models, please fix TensorFlow installation (see FIX_TENSORFLOW_ERROR.md)")

if __name__ == "__main__":
    main()

