"""
Machine Learning Models Module
Implements ML models as per thesis:
- Support Vector Machine (SVM)
- Decision Tree
- K-Nearest Neighbors (KNN)
- XGBoost
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd


class MLModels:
    def __init__(self):
        self.models = {
            'SVM': SVC(random_state=42),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'KNN': KNeighborsClassifier(n_neighbors=5),
            'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss')
        }
        self.results = {}
        
    def train_and_evaluate(self, X_train, y_train, X_test, y_test):
        """
        Train and evaluate all ML models
        Returns results matching thesis Table 4.1
        """
        print("\n=== Training Machine Learning Models ===")
        results = []
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Train
            model.fit(X_train, y_train)
            
            # Predict
            y_pred = model.predict(X_test)
            
            # Evaluate
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            # Store results
            result = {
                'Model': name,
                'Accuracy': f"{accuracy*100:.2f}%",
                'Precision': f"{precision*100:.2f}%",
                'Recall': f"{recall*100:.2f}%",
                'F1-score': f"{f1*100:.2f}%"
            }
            results.append(result)
            self.results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'predictions': y_pred,
                'model': model
            }
            
            print(f"  Accuracy: {accuracy*100:.2f}%")
            print(f"  Precision: {precision*100:.2f}%")
            print(f"  Recall: {recall*100:.2f}%")
            print(f"  F1-score: {f1*100:.2f}%")
        
        # Create results DataFrame (matching Table 4.1 format)
        results_df = pd.DataFrame(results)
        print("\n=== Machine Learning Models Results (Table 4.1) ===")
        print(results_df.to_string(index=False))
        
        return results_df, self.results
    
    def get_best_model(self):
        """Get the best performing ML model"""
        best_model_name = max(self.results.keys(), 
                             key=lambda x: self.results[x]['accuracy'])
        return best_model_name, self.results[best_model_name]

