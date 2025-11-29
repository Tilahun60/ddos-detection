"""
Hyperparameter Tuning Module
Implements hyperparameter optimization as per thesis:
- Learning rate: 0.001 (optimal)
- Batch size: 16 (optimal)
- Optimizer: RMSprop (optimal)
"""

import numpy as np
from attention_lstm import AttentionSeq2SeqLSTM
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd


class HyperparameterTuner:
    def __init__(self, input_shape, num_classes=1):
        self.input_shape = input_shape
        self.num_classes = num_classes  # 1 for binary classification
        self.results = {}
        
    def prepare_sequential_data(self, X):
        """Prepare data for sequential models"""
        return X.values.reshape(X.shape[0], 1, X.shape[1])
    
    def tune_learning_rate(self, X_train, y_train, X_val, y_val,
                          learning_rates=[0.001, 0.01, 0.1],
                          epochs=100, batch_size=16):
        """
        Tune learning rate
        As per thesis Table 4.3: 0.001 is optimal
        """
        print("\n=== Hyperparameter Tuning: Learning Rate ===")
        results = []
        
        for lr in learning_rates:
            print(f"\nTesting learning rate: {lr}")
            
            # Prepare data
            X_train_seq = self.prepare_sequential_data(X_train)
            X_val_seq = self.prepare_sequential_data(X_val)
            
            # Build and compile model
            model_builder = AttentionSeq2SeqLSTM(self.input_shape, self.num_classes)
            model = model_builder.build_model()
            model = model_builder.compile_model(optimizer='adam', learning_rate=lr)
            model_builder.model = model
            
            # Train
            history = model_builder.train(
                X_train_seq, y_train, X_val_seq, y_val,
                epochs=epochs, batch_size=batch_size, verbose=0
            )
            
            # Evaluate
            eval_results = model_builder.evaluate(X_val_seq, y_val)
            
            result = {
                'Learning Rate': lr,
                'Accuracy': f"{eval_results['accuracy']*100:.2f}%",
                'Precision': f"{eval_results['precision']*100:.2f}%",
                'Recall': f"{eval_results['recall']*100:.2f}%",
                'F1-score': f"{eval_results['f1']*100:.2f}%"
            }
            results.append(result)
            
            self.results[f'lr_{lr}'] = eval_results
            
            print(f"  Accuracy: {eval_results['accuracy']*100:.2f}%")
            print(f"  Precision: {eval_results['precision']*100:.2f}%")
            print(f"  Recall: {eval_results['recall']*100:.2f}%")
            print(f"  F1-score: {eval_results['f1']*100:.2f}%")
        
        results_df = pd.DataFrame(results)
        print("\n=== Learning Rate Tuning Results (Table 4.3) ===")
        print(results_df.to_string(index=False))
        
        return results_df
    
    def tune_batch_size(self, X_train, y_train, X_val, y_val,
                       batch_sizes=[16, 32, 64],
                       epochs=100, learning_rate=0.001):
        """
        Tune batch size
        As per thesis Table 4.4: 16 is optimal
        """
        print("\n=== Hyperparameter Tuning: Batch Size ===")
        results = []
        
        for batch_size in batch_sizes:
            print(f"\nTesting batch size: {batch_size}")
            
            # Prepare data
            X_train_seq = self.prepare_sequential_data(X_train)
            X_val_seq = self.prepare_sequential_data(X_val)
            
            # Build and compile model
            model_builder = AttentionSeq2SeqLSTM(self.input_shape, self.num_classes)
            model = model_builder.build_model()
            model = model_builder.compile_model(optimizer='rmsprop', learning_rate=learning_rate)
            model_builder.model = model
            
            # Train
            history = model_builder.train(
                X_train_seq, y_train, X_val_seq, y_val,
                epochs=epochs, batch_size=batch_size, verbose=0
            )
            
            # Evaluate
            eval_results = model_builder.evaluate(X_val_seq, y_val)
            
            result = {
                'Batch Size': batch_size,
                'Accuracy': f"{eval_results['accuracy']*100:.2f}%",
                'Precision': f"{eval_results['precision']*100:.2f}%",
                'Recall': f"{eval_results['recall']*100:.2f}%",
                'F1-score': f"{eval_results['f1']*100:.2f}%"
            }
            results.append(result)
            
            self.results[f'batch_{batch_size}'] = eval_results
            
            print(f"  Accuracy: {eval_results['accuracy']*100:.2f}%")
            print(f"  Precision: {eval_results['precision']*100:.2f}%")
            print(f"  Recall: {eval_results['recall']*100:.2f}%")
            print(f"  F1-score: {eval_results['f1']*100:.2f}%")
        
        results_df = pd.DataFrame(results)
        print("\n=== Batch Size Tuning Results (Table 4.4) ===")
        print(results_df.to_string(index=False))
        
        return results_df
    
    def tune_optimizer(self, X_train, y_train, X_val, y_val,
                      optimizers=['Adam', 'RMSprop', 'SGD'],
                      epochs=100, batch_size=32, learning_rate=0.001):
        """
        Tune optimizer
        As per thesis Table 4.5: RMSprop is optimal
        """
        print("\n=== Hyperparameter Tuning: Optimizer ===")
        results = []
        
        for optimizer in optimizers:
            print(f"\nTesting optimizer: {optimizer}")
            
            # Prepare data
            X_train_seq = self.prepare_sequential_data(X_train)
            X_val_seq = self.prepare_sequential_data(X_val)
            
            # Build and compile model
            model_builder = AttentionSeq2SeqLSTM(self.input_shape, self.num_classes)
            model = model_builder.build_model()
            model = model_builder.compile_model(optimizer=optimizer.lower(), learning_rate=learning_rate)
            model_builder.model = model
            
            # Train
            history = model_builder.train(
                X_train_seq, y_train, X_val_seq, y_val,
                epochs=epochs, batch_size=batch_size, verbose=0
            )
            
            # Evaluate
            eval_results = model_builder.evaluate(X_val_seq, y_val)
            
            result = {
                'Optimizer': optimizer,
                'Accuracy': f"{eval_results['accuracy']*100:.2f}%",
                'Precision': f"{eval_results['precision']*100:.2f}%",
                'Recall': f"{eval_results['recall']*100:.2f}%",
                'F1-score': f"{eval_results['f1']*100:.2f}%"
            }
            results.append(result)
            
            self.results[f'opt_{optimizer}'] = eval_results
            
            print(f"  Accuracy: {eval_results['accuracy']*100:.2f}%")
            print(f"  Precision: {eval_results['precision']*100:.2f}%")
            print(f"  Recall: {eval_results['recall']*100:.2f}%")
            print(f"  F1-score: {eval_results['f1']*100:.2f}%")
        
        results_df = pd.DataFrame(results)
        print("\n=== Optimizer Tuning Results (Table 4.5) ===")
        print(results_df.to_string(index=False))
        
        return results_df

