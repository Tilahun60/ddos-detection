"""
Attention-Based Seq2Seq LSTM Model
Implements the enhanced model from the thesis that achieved 99.71% accuracy
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt


class AttentionLayer(layers.Layer):
    """Additive Attention Mechanism"""
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        
    def build(self, input_shape):
        # Input shape: (batch_size, timesteps, features)
        self.W = self.add_weight(
            name='attention_weight',
            shape=(input_shape[-1], 1),
            initializer='random_normal',
            trainable=True
        )
        self.b = self.add_weight(
            name='attention_bias',
            shape=(input_shape[1],),
            initializer='zeros',
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)
        
    def call(self, inputs):
        # Additive attention: score = tanh(W * h + b)
        # inputs shape: (batch_size, timesteps, features)
        # Expand W for broadcasting: (batch_size, timesteps, features) @ (features, 1) -> (batch_size, timesteps, 1)
        score = tf.nn.tanh(tf.matmul(inputs, self.W) + tf.expand_dims(self.b, axis=0))
        attention_weights = tf.nn.softmax(score, axis=1)
        
        # Weighted sum: (batch_size, timesteps, 1) * (batch_size, timesteps, features) -> (batch_size, features)
        context = tf.reduce_sum(attention_weights * inputs, axis=1)
        return context, attention_weights
    
    def get_config(self):
        config = super(AttentionLayer, self).get_config()
        return config


class AttentionSeq2SeqLSTM:
    def __init__(self, input_shape, num_classes=1):
        self.input_shape = input_shape
        self.num_classes = num_classes  # 1 for binary classification
        self.model = None
        self.history = None
        
    def build_model(self, lstm_units=128, dense_units=32):
        """
        Build Attention-Based Seq2Seq LSTM Model
        Architecture as per thesis
        """
        inputs = layers.Input(shape=(1, self.input_shape[0]))
        
        # Encoder: LSTM layers
        lstm1 = layers.LSTM(lstm_units, return_sequences=True)(inputs)
        lstm1 = layers.Dropout(0.3)(lstm1)
        
        lstm2 = layers.LSTM(lstm_units // 2, return_sequences=True)(lstm1)
        lstm2 = layers.Dropout(0.3)(lstm2)
        
        # Attention mechanism
        attention_layer = AttentionLayer()
        context, attention_weights = attention_layer(lstm2)
        
        # Decoder: Dense layers
        dense1 = layers.Dense(dense_units, activation='relu')(context)
        dense1 = layers.Dropout(0.2)(dense1)
        
        dense2 = layers.Dense(dense_units // 2, activation='relu')(dense1)
        dense2 = layers.Dropout(0.2)(dense2)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='sigmoid')(dense2)
        
        model = models.Model(inputs=inputs, outputs=outputs)
        return model
    
    def compile_model(self, optimizer='rmsprop', learning_rate=0.001):
        """
        Compile model with optimizer
        As per thesis: RMSprop with learning_rate=0.001 is optimal
        """
        if optimizer.lower() == 'rmsprop':
            opt = optimizers.RMSprop(learning_rate=learning_rate)
        elif optimizer.lower() == 'adam':
            opt = optimizers.Adam(learning_rate=learning_rate)
        elif optimizer.lower() == 'sgd':
            opt = optimizers.SGD(learning_rate=learning_rate)
        else:
            opt = optimizers.RMSprop(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=opt,
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        return self.model
    
    def train(self, X_train, y_train, X_val, y_val,
             epochs=100, batch_size=16, verbose=1):
        """
        Train the model
        As per thesis: batch_size=16, learning_rate=0.001, optimizer=RMSprop
        """
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
        ]
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        return self.history
    
    def evaluate(self, X_test, y_test):
        """Evaluate the model"""
        y_pred_proba = self.model.predict(X_test, verbose=0)
        # Handle both 1D and 2D outputs
        if y_pred_proba.ndim > 1:
            y_pred_proba = y_pred_proba.flatten()
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'predictions': y_pred,
            'confusion_matrix': cm
        }
        
        return results
    
    def plot_training_history(self, save_path='training_history.png'):
        """Plot training history"""
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Accuracy
        axes[0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True)
        
        # Loss
        axes[1].plot(self.history.history['loss'], label='Training Loss')
        axes[1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history saved to {save_path}")
        plt.close()
    
    def plot_confusion_matrix(self, y_test, y_pred, save_path='confusion_matrix.png'):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        import seaborn as sns
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Benign', 'Malign'],
                   yticklabels=['Benign', 'Malign'])
        plt.title('Confusion Matrix - Attention-Based Seq2Seq LSTM')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
        plt.close()

