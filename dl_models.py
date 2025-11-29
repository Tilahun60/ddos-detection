"""
Deep Learning Models Module
Implements DL models as per thesis:
- Feedforward Neural Network (FNN)
- Long Short-Term Memory (LSTM)
- Bidirectional RNN (Bi-RNN)
- Transformer
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd


class DLModels:
    def __init__(self, input_shape, num_classes=1):
        self.input_shape = input_shape
        self.num_classes = num_classes  # 1 for binary classification
        self.models = {}
        self.results = {}
        self.histories = {}
        
    def build_fnn(self):
        """Build Feedforward Neural Network"""
        model = models.Sequential([
            layers.Dense(128, activation='relu', input_shape=self.input_shape),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='sigmoid')  # 1 output for binary
        ])
        return model
    
    def build_lstm(self, sequence_length=1):
        """Build LSTM model"""
        # Reshape input for LSTM (samples, timesteps, features)
        # For non-sequential data, we treat each feature as a timestep
        model = models.Sequential([
            layers.LSTM(128, return_sequences=True, input_shape=(sequence_length, self.input_shape[0])),
            layers.Dropout(0.3),
            layers.LSTM(64, return_sequences=False),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='sigmoid')  # 1 output for binary
        ])
        return model
    
    def build_bi_rnn(self, sequence_length=1):
        """Build Bidirectional RNN model"""
        model = models.Sequential([
            layers.Bidirectional(layers.LSTM(128, return_sequences=True), 
                               input_shape=(sequence_length, self.input_shape[0])),
            layers.Dropout(0.3),
            layers.Bidirectional(layers.LSTM(64, return_sequences=False)),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='sigmoid')  # 1 output for binary
        ])
        return model
    
    def build_transformer(self, sequence_length=1, d_model=64, num_heads=4, num_layers=2):
        """Build Transformer model"""
        inputs = layers.Input(shape=(sequence_length, self.input_shape[0]))
        
        # Positional encoding
        x = layers.Dense(d_model)(inputs)
        
        # Multi-head attention layers
        for _ in range(num_layers):
            attn_output = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model)(x, x)
            x = layers.LayerNormalization()(x + attn_output)
            ffn_output = layers.Dense(d_model * 4, activation='relu')(x)
            ffn_output = layers.Dense(d_model)(ffn_output)
            x = layers.LayerNormalization()(x + ffn_output)
        
        # Global average pooling
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(32, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        outputs = layers.Dense(self.num_classes, activation='sigmoid')(x)  # 1 output for binary
        
        model = models.Model(inputs, outputs)
        return model
    
    def prepare_sequential_data(self, X, sequence_length=1):
        """Prepare data for sequential models (LSTM, Bi-RNN, Transformer)"""
        # Reshape to (samples, timesteps, features)
        # For non-sequential data, we treat each feature as a timestep
        if sequence_length == 1:
            # Simple reshape: each sample becomes (1, n_features)
            X_seq = X.values.reshape(X.shape[0], 1, X.shape[1])
        else:
            # For longer sequences, we'd need to create sliding windows
            # For now, use sequence_length=1
            X_seq = X.values.reshape(X.shape[0], 1, X.shape[1])
        return X_seq
    
    def compile_model(self, model, optimizer='adam', learning_rate=0.001):
        """Compile model with specified optimizer"""
        if optimizer.lower() == 'adam':
            opt = optimizers.Adam(learning_rate=learning_rate)
        elif optimizer.lower() == 'rmsprop':
            opt = optimizers.RMSprop(learning_rate=learning_rate)
        elif optimizer.lower() == 'sgd':
            opt = optimizers.SGD(learning_rate=learning_rate)
        else:
            opt = optimizers.Adam(learning_rate=learning_rate)
        
        model.compile(
            optimizer=opt,
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        return model
    
    def train_model(self, model, X_train, y_train, X_val, y_val, 
                   epochs=100, batch_size=32, verbose=1):
        """Train a deep learning model"""
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
        ]
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        return history
    
    def evaluate_all_models(self, X_train, y_train, X_test, y_test, 
                           epochs=100, batch_size=32):
        """
        Train and evaluate all DL models
        Returns results matching thesis Table 4.2
        """
        print("\n=== Training Deep Learning Models ===")
        
        # Prepare sequential data for sequential models
        X_train_seq = self.prepare_sequential_data(X_train)
        X_test_seq = self.prepare_sequential_data(X_test)
        
        # Prepare validation set (20% of training)
        val_size = int(len(X_train) * 0.2)
        
        # For sequential models
        X_val_seq = X_train_seq[-val_size:]
        y_val = y_train[-val_size:]
        X_train_final_seq = X_train_seq[:-val_size]
        y_train_final = y_train[:-val_size]
        
        # For FNN (non-sequential)
        X_train_fnn = X_train.values[:-val_size]
        X_val_fnn = X_train.values[-val_size:]
        
        models_config = {
            'FNN': {'build': self.build_fnn, 'sequential': False},
            'LSTM': {'build': self.build_lstm, 'sequential': True},
            'Bi-RNN': {'build': self.build_bi_rnn, 'sequential': True},
            'Transformer': {'build': self.build_transformer, 'sequential': True}
        }
        
        results = []
        
        for name, config in models_config.items():
            print(f"\nTraining {name}...")
            
            # Build model
            model = config['build']()
            
            # Compile
            model = self.compile_model(model, optimizer='adam', learning_rate=0.001)
            
            # Prepare data
            if config['sequential']:
                X_train_model = X_train_final_seq
                X_test_model = X_test_seq
                X_val_model = X_val_seq
            else:
                # For FNN, use original 2D data (not sequential)
                X_train_model = X_train_fnn
                X_test_model = X_test.values
                X_val_model = X_val_fnn
            
            # Train
            history = self.train_model(
                model, X_train_model, y_train_final, X_val_model, y_val,
                epochs=epochs, batch_size=batch_size, verbose=0
            )
            
            # Predict
            y_pred_proba = model.predict(X_test_model, verbose=0)
            # Handle both 1D and 2D outputs
            if y_pred_proba.ndim > 1:
                y_pred_proba = y_pred_proba.flatten()
            y_pred = (y_pred_proba > 0.5).astype(int)
            
            # Evaluate
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            # Store
            result = {
                'Model': name,
                'Accuracy': f"{accuracy*100:.2f}%",
                'Precision': f"{precision*100:.2f}%",
                'Recall': f"{recall*100:.2f}%",
                'F1-score': f"{f1*100:.2f}%"
            }
            results.append(result)
            
            self.models[name] = model
            self.results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'predictions': y_pred,
                'history': history
            }
            self.histories[name] = history
            
            print(f"  Accuracy: {accuracy*100:.2f}%")
            print(f"  Precision: {precision*100:.2f}%")
            print(f"  Recall: {recall*100:.2f}%")
            print(f"  F1-score: {f1*100:.2f}%")
        
        # Create results DataFrame (matching Table 4.2 format)
        results_df = pd.DataFrame(results)
        print("\n=== Deep Learning Models Results (Table 4.2) ===")
        print(results_df.to_string(index=False))
        
        return results_df, self.results
    
    def get_best_model(self):
        """Get the best performing DL model"""
        best_model_name = max(self.results.keys(), 
                             key=lambda x: self.results[x]['accuracy'])
        return best_model_name, self.results[best_model_name]

