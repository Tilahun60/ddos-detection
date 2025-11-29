"""
Main Execution Script
Replicates the complete thesis workflow:
1. Data Preprocessing
2. Feature Selection (Pearson Correlation - 19 features)
3. Machine Learning Models
4. Deep Learning Models
5. Attention-Based Seq2Seq LSTM
6. Hyperparameter Tuning
7. Final Evaluation
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

from data_preprocessing import DataPreprocessor
from feature_selection import PearsonFeatureSelector
from ml_models import MLModels
from dl_models import DLModels
from attention_lstm import AttentionSeq2SeqLSTM
from hyperparameter_tuning import HyperparameterTuner


def main():
    print("=" * 80)
    print("ENHANCED DDOS ATTACK DETECTION - THESIS REPLICATION")
    print("=" * 80)
    
    # Configuration
    DATA_PATH = 'dataset_sdn.csv'  # Correct dataset matching thesis (104,345 rows, 23 features)
    TARGET_COL = 'label'  # Target column name
    N_FEATURES = 19  # As per thesis: 19 features selected from 23
    
    # Check if dataset exists
    import os
import utils.transport
import utils.session
    if not os.path.exists(DATA_PATH):
        print(f"\nERROR: Dataset file '{DATA_PATH}' not found!")
        print("Please download the DDoS SDN dataset from Kaggle and place it in the project directory.")
        print("Expected file name: ddos_sdn_dataset.csv")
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
    feature_selector.visualize_correlation(X, save_path='correlation_matrix.png')
    
    print(f"\nSelected {len(feature_selector.selected_features)} features")
    print(f"Feature names: {feature_selector.selected_features}")
    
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
    print(f"Training class distribution:\n{pd.Series(y_train).value_counts()}")
    print(f"Test class distribution:\n{pd.Series(y_test).value_counts()}")
    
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
    
    # Get best ML model
    best_ml_name, best_ml_result = ml_models.get_best_model()
    print(f"\nBest ML Model: {best_ml_name}")
    print(f"  Accuracy: {best_ml_result['accuracy']*100:.2f}%")
    
    # ============================================================================
    # STEP 5: DEEP LEARNING MODELS
    # ============================================================================
    print("\n" + "=" * 80)
    print("STEP 5: DEEP LEARNING MODELS")
    print("=" * 80)
    
    input_shape = (X_train.shape[1],)
    dl_models = DLModels(input_shape=input_shape, num_classes=1)  # 1 for binary classification
    dl_results_df, dl_results = dl_models.evaluate_all_models(
        X_train, y_train, X_test, y_test,
        epochs=100, batch_size=32
    )
    
    # Save DL results
    dl_results_df.to_csv('dl_models_results.csv', index=False)
    
    # Get best DL model
    best_dl_name, best_dl_result = dl_models.get_best_model()
    print(f"\nBest DL Model: {best_dl_name}")
    print(f"  Accuracy: {best_dl_result['accuracy']*100:.2f}%")
    
    # ============================================================================
    # STEP 6: ATTENTION-BASED SEQ2SEQ LSTM (ENHANCED MODEL)
    # ============================================================================
    print("\n" + "=" * 80)
    print("STEP 6: ATTENTION-BASED SEQ2SEQ LSTM MODEL")
    print("=" * 80)
    
    # Prepare sequential data
    X_train_seq = X_train.values.reshape(X_train.shape[0], 1, X_train.shape[1])
    X_test_seq = X_test.values.reshape(X_test.shape[0], 1, X_test.shape[1])
    
    # Create validation set
    val_size = int(len(X_train) * 0.2)
    X_val_seq = X_train_seq[-val_size:]
    y_val = y_train[-val_size:]
    X_train_final = X_train_seq[:-val_size]
    y_train_final = y_train[:-val_size]
    
    # Build and train Attention-Based Seq2Seq LSTM
    attention_model = AttentionSeq2SeqLSTM(input_shape=input_shape, num_classes=1)  # 1 for binary
    attention_model.model = attention_model.build_model()
    attention_model.compile_model(optimizer='rmsprop', learning_rate=0.001)
    
    print("\nTraining Attention-Based Seq2Seq LSTM...")
    history = attention_model.train(
        X_train_final, y_train_final, X_val_seq, y_val,
        epochs=100, batch_size=16, verbose=1
    )
    
    # Evaluate
    attention_results = attention_model.evaluate(X_test_seq, y_test)
    
    print("\n=== Attention-Based Seq2Seq LSTM Results ===")
    print(f"Accuracy: {attention_results['accuracy']*100:.2f}%")
    print(f"Precision: {attention_results['precision']*100:.2f}%")
    print(f"Recall: {attention_results['recall']*100:.2f}%")
    print(f"F1-score: {attention_results['f1']*100:.2f}%")
    
    # Plot training history
    attention_model.plot_training_history('attention_lstm_training_history.png')
    
    # Plot confusion matrix
    attention_model.plot_confusion_matrix(
        y_test, attention_results['predictions'],
        'attention_lstm_confusion_matrix.png'
    )
    
    # ============================================================================
    # STEP 7: HYPERPARAMETER TUNING
    # ============================================================================
    print("\n" + "=" * 80)
    print("STEP 7: HYPERPARAMETER TUNING")
    print("=" * 80)
    
    tuner = HyperparameterTuner(input_shape=input_shape, num_classes=2)
    
    # Tune learning rate
    lr_results = tuner.tune_learning_rate(
        X_train_final.reshape(X_train_final.shape[0], -1),
        y_train_final,
        X_val_seq.reshape(X_val_seq.shape[0], -1),
        y_val,
        learning_rates=[0.001, 0.01, 0.1],
        epochs=100,
        batch_size=16
    )
    lr_results.to_csv('learning_rate_tuning.csv', index=False)
    
    # Tune batch size
    batch_results = tuner.tune_batch_size(
        X_train_final.reshape(X_train_final.shape[0], -1),
        y_train_final,
        X_val_seq.reshape(X_val_seq.shape[0], -1),
        y_val,
        batch_sizes=[16, 32, 64],
        epochs=100,
        learning_rate=0.001
    )
    batch_results.to_csv('batch_size_tuning.csv', index=False)
    
    # Tune optimizer
    opt_results = tuner.tune_optimizer(
        X_train_final.reshape(X_train_final.shape[0], -1),
        y_train_final,
        X_val_seq.reshape(X_val_seq.shape[0], -1),
        y_val,
        optimizers=['Adam', 'RMSprop', 'SGD'],
        epochs=100,
        batch_size=32,
        learning_rate=0.001
    )
    opt_results.to_csv('optimizer_tuning.csv', index=False)
    
    # ============================================================================
    # STEP 8: FINAL OPTIMIZED MODEL
    # ============================================================================
    print("\n" + "=" * 80)
    print("STEP 8: FINAL OPTIMIZED MODEL")
    print("=" * 80)
    
    # Build final optimized model with best hyperparameters
    # As per thesis: learning_rate=0.001, batch_size=16, optimizer=RMSprop
    final_model = AttentionSeq2SeqLSTM(input_shape=input_shape, num_classes=1)  # 1 for binary
    final_model.model = final_model.build_model()
    final_model.compile_model(optimizer='rmsprop', learning_rate=0.001)
    
    print("\nTraining final optimized model...")
    final_history = final_model.train(
        X_train_final, y_train_final, X_val_seq, y_val,
        epochs=100, batch_size=16, verbose=1
    )
    
    # Final evaluation
    final_results = final_model.evaluate(X_test_seq, y_test)
    
    print("\n" + "=" * 80)
    print("FINAL RESULTS - OPTIMIZED ATTENTION-BASED SEQ2SEQ LSTM")
    print("=" * 80)
    print(f"Accuracy:  {final_results['accuracy']*100:.2f}%")
    print(f"Precision: {final_results['precision']*100:.2f}%")
    print(f"Recall:    {final_results['recall']*100:.2f}%")
    print(f"F1-score:  {final_results['f1']*100:.2f}%")
    print("\nConfusion Matrix:")
    print(final_results['confusion_matrix'])
    
    # Save final results
    final_results_df = pd.DataFrame([{
        'Model': 'Attention-Based Seq2Seq LSTM (Optimized)',
        'Accuracy': f"{final_results['accuracy']*100:.2f}%",
        'Precision': f"{final_results['precision']*100:.2f}%",
        'Recall': f"{final_results['recall']*100:.2f}%",
        'F1-score': f"{final_results['f1']*100:.2f}%"
    }])
    final_results_df.to_csv('final_model_results.csv', index=False)
    
    # Plot final model training history
    final_model.plot_training_history('final_model_training_history.png')
    final_model.plot_confusion_matrix(
        y_test, final_results['predictions'],
        'final_model_confusion_matrix.png'
    )
    
    # Save model
    final_model.model.save('final_ddos_detection_model.h5')
    print("\nModel saved to: final_ddos_detection_model.h5")
    
    # ============================================================================
    # STEP 9: COMPARISON SUMMARY
    # ============================================================================
    print("\n" + "=" * 80)
    print("STEP 9: COMPARISON SUMMARY")
    print("=" * 80)
    
    # Compare unoptimized LSTM vs optimized Attention LSTM
    print("\n=== Model Comparison (Table 4.6) ===")
    print(f"Un-optimized LSTM:")
    print(f"  Accuracy: {dl_results['LSTM']['accuracy']*100:.2f}%")
    print(f"  Recall:   {dl_results['LSTM']['recall']*100:.2f}%")
    print(f"\nOptimized Attention-Based Seq2Seq LSTM:")
    print(f"  Accuracy: {final_results['accuracy']*100:.2f}%")
    print(f"  Recall:   {final_results['recall']*100:.2f}%")
    print(f"\nImprovement:")
    print(f"  Accuracy: {(final_results['accuracy'] - dl_results['LSTM']['accuracy'])*100:.2f}%")
    print(f"  Recall:   {(final_results['recall'] - dl_results['LSTM']['recall'])*100:.2f}%")
    
    print("\n" + "=" * 80)
    print("THESIS REPLICATION COMPLETE!")
    print("=" * 80)
    print("\nAll results have been saved to CSV files and visualizations to PNG files.")
    print("Model saved to: final_ddos_detection_model.h5")


if __name__ == "__main__":
    main()

