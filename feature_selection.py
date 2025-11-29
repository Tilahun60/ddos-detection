"""
Feature Selection Module
Implements Pearson Correlation-based feature selection
As per thesis: Selected 19 features from 23 original features
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


class PearsonFeatureSelector:
    def __init__(self, threshold=0.95):
        """
        Initialize feature selector
        threshold: Correlation threshold for removing highly correlated features
        """
        self.threshold = threshold
        self.selected_features = []
        self.correlation_matrix = None
        
    def calculate_correlation(self, X):
        """Calculate Pearson correlation matrix"""
        print("\n=== Calculating Pearson Correlation Matrix ===")
        self.correlation_matrix = X.corr().abs()
        return self.correlation_matrix
    
    def select_features(self, X, target=None, n_features=19):
        """
        Select features using Pearson correlation
        As per thesis: 19 features selected from 23 original features
        """
        print(f"\n=== Feature Selection (Target: {n_features} features) ===")
        print(f"Original number of features: {X.shape[1]}")
        
        # Calculate correlation matrix
        corr_matrix = self.calculate_correlation(X)
        
        # If target is provided, use correlation with target
        if target is not None:
            # Calculate correlation with target
            target_corr = X.corrwith(pd.Series(target)).abs().sort_values(ascending=False)
            print(f"\nTop features by correlation with target:")
            print(target_corr.head(10))
            
            # Select top n_features based on correlation with target
            self.selected_features = target_corr.head(n_features).index.tolist()
        else:
            # Remove highly correlated features
            # Create a mask for highly correlated features
            upper_triangle = np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
            high_corr_pairs = np.where((corr_matrix > self.threshold) & upper_triangle)
            
            # Get features to remove (keep the one with higher variance)
            to_remove = set()
            for i, j in zip(high_corr_pairs[0], high_corr_pairs[1]):
                if X.iloc[:, i].var() < X.iloc[:, j].var():
                    to_remove.add(X.columns[i])
                else:
                    to_remove.add(X.columns[j])
            
            # Select features (all except highly correlated ones, then take top n_features)
            remaining_features = [f for f in X.columns if f not in to_remove]
            
            # If we have more features than needed, select based on variance
            if len(remaining_features) > n_features:
                feature_variance = X[remaining_features].var().sort_values(ascending=False)
                self.selected_features = feature_variance.head(n_features).index.tolist()
            else:
                self.selected_features = remaining_features[:n_features]
        
        print(f"\nSelected {len(self.selected_features)} features:")
        print(self.selected_features)
        
        return X[self.selected_features]
    
    def visualize_correlation(self, X, save_path='correlation_matrix.png'):
        """Visualize correlation matrix"""
        if self.correlation_matrix is None:
            self.calculate_correlation(X)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(self.correlation_matrix, annot=False, cmap='coolwarm', 
                   center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        plt.title('Pearson Correlation Matrix')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nCorrelation matrix saved to {save_path}")
        plt.close()

