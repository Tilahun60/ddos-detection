"""
Data Preprocessing Module
Replicates the preprocessing steps from the thesis:
- Data Cleaning (missing values, outliers)
- Data Transformation
- Class Balancing using SMOTE
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')
import sys
import os
# Fix encoding issues on Windows
if sys.platform == 'win32':
    os.environ['PYTHONIOENCODING'] = 'utf-8'


class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.smote = SMOTE(random_state=42)
        
    def load_data(self, file_path):
        """Load the DDoS SDN dataset"""
        print(f"Loading data from {file_path}...")
        df = pd.read_csv(file_path)
        print(f"Original dataset shape: {df.shape}")
        return df
    
    def clean_data(self, df):
        """
        Data Cleaning:
        - Handle missing values
        - Remove outliers
        """
        print("\n=== Data Cleaning ===")
        print(f"Initial rows: {len(df)}")
        
        # Handle missing values
        print(f"Missing values before cleaning: {df.isnull().sum().sum()}")
        df = df.dropna()
        print(f"Rows after removing missing values: {len(df)}")
        
        # Remove duplicates
        initial_rows = len(df)
        df = df.drop_duplicates()
        print(f"Rows after removing duplicates: {len(df)} (removed {initial_rows - len(df)})")
        
        # Outlier detection and removal using IQR method
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col != 'label']  # Exclude target if exists
        
        Q1 = df[numeric_cols].quantile(0.25)
        Q3 = df[numeric_cols].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Remove outliers
        mask = ((df[numeric_cols] >= lower_bound) & (df[numeric_cols] <= upper_bound)).all(axis=1)
        df = df[mask]
        print(f"Rows after removing outliers: {len(df)}")
        
        return df
    
    def transform_data(self, df, target_col='label'):
        """
        Data Transformation:
        - Encode categorical variables
        - Scale numerical features
        """
        print("\n=== Data Transformation ===")
        
        # Identify target column (could be 'label', 'Label', or similar)
        if target_col not in df.columns:
            # Try to find label column
            possible_labels = [col for col in df.columns if 'label' in col.lower() or 'target' in col.lower()]
            if possible_labels:
                target_col = possible_labels[0]
            else:
                # Assume last column is target
                target_col = df.columns[-1]
        
        # Separate features and target
        X = df.drop(columns=[target_col], errors='ignore')
        y = df[target_col]
        
        # Encode target if needed (should be 0 for benign, 1 for malign)
        if y.dtype == 'object':
            y = self.label_encoder.fit_transform(y)
        else:
            # Ensure binary: 0 (benign) and 1 (malign)
            y = (y > 0).astype(int)
        
        # Handle categorical/string columns
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        print(f"Categorical columns to encode: {categorical_cols}")
        print(f"Numeric columns: {len(numeric_cols)}")
        
        # Encode categorical columns
        X_encoded = X.copy()
        label_encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
        
        # Scale all features (now all numeric)
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_encoded),
            columns=X_encoded.columns,
            index=X_encoded.index
        )
        
        print(f"Features shape: {X_scaled.shape}")
        print(f"Target distribution:\n{pd.Series(y).value_counts()}")
        
        return X_scaled, y, X_scaled.columns.tolist()
    
    def balance_classes(self, X, y):
        """
        Class Balancing using SMOTE
        As mentioned in thesis: dataset reduced from 104,345 to 103,839 after preprocessing
        """
        print("\n=== Class Balancing (SMOTE) ===")
        print(f"Before balancing - Class distribution:\n{pd.Series(y).value_counts()}")
        
        # Apply SMOTE
        X_balanced, y_balanced = self.smote.fit_resample(X, y)
        
        print(f"After balancing - Class distribution:\n{pd.Series(y_balanced).value_counts()}")
        print(f"Final dataset shape: {X_balanced.shape}")
        
        return pd.DataFrame(X_balanced, columns=X.columns), y_balanced
    
    def preprocess_pipeline(self, file_path, target_col='label'):
        """
        Complete preprocessing pipeline
        """
        # Load data
        df = self.load_data(file_path)
        
        # Clean data
        df = self.clean_data(df)
        
        # Transform data
        X, y, feature_names = self.transform_data(df, target_col)
        
        # Balance classes
        X_balanced, y_balanced = self.balance_classes(X, y)
        
        return X_balanced, y_balanced, feature_names

