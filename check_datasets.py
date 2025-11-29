import pandas as pd
import numpy as np

print("=" * 80)
print("DATASET COMPARISON - THESIS REQUIREMENTS")
print("=" * 80)
print("\nThesis Requirements:")
print("- 104,345 rows")
print("- 23 features")
print("- Binary classification (benign=0, malign=1)")
print("- Contains TCP, UDP, and ICMP flood attacks")
print("=" * 80)

# Check first dataset
print("\n" + "=" * 80)
print("DATASET 1: dataset_sdn.csv")
print("=" * 80)
try:
    df1 = pd.read_csv('dataset_sdn.csv')
    print(f"Shape: {df1.shape} (rows, columns)")
    print(f"Number of features: {len(df1.columns) - 1} (excluding target)")
    print(f"Total columns: {len(df1.columns)}")
    print(f"\nColumn names:")
    for i, col in enumerate(df1.columns):
        print(f"  {i+1}. {col}")
    
    # Check target column
    target_col = df1.columns[-1]
    print(f"\nTarget column: {target_col}")
    print(f"Target distribution:")
    print(df1[target_col].value_counts())
    print(f"Target unique values: {df1[target_col].unique()}")
    
    # Check for missing values
    print(f"\nMissing values: {df1.isnull().sum().sum()}")
    
    # Check data types
    print(f"\nData types:")
    print(df1.dtypes.value_counts())
    
    print(f"\n✓ Matches thesis (104,345 rows, 23 features): {df1.shape[0] == 104345 and len(df1.columns) == 24}")
    
except Exception as e:
    print(f"Error reading dataset_sdn.csv: {e}")

# Check second dataset
print("\n" + "=" * 80)
print("DATASET 2: dataset_new/SDN_DDOS_dataset.csv")
print("=" * 80)
try:
    df2 = pd.read_csv('dataset_new/SDN_DDOS_dataset.csv')
    print(f"Shape: {df2.shape} (rows, columns)")
    print(f"Number of features: {len(df2.columns) - 1} (excluding target)")
    print(f"Total columns: {len(df2.columns)}")
    print(f"\nColumn names:")
    for i, col in enumerate(df2.columns):
        print(f"  {i+1}. {col}")
    
    # Check target column
    target_col = df2.columns[-1]
    print(f"\nTarget column: {target_col}")
    print(f"Target distribution:")
    print(df2[target_col].value_counts())
    print(f"Target unique values: {df2[target_col].unique()}")
    
    # Check for missing values
    print(f"\nMissing values: {df2.isnull().sum().sum()}")
    
    # Check data types
    print(f"\nData types:")
    print(df2.dtypes.value_counts())
    
    print(f"\n✓ Matches thesis (104,345 rows, 23 features): {df2.shape[0] == 104345 and len(df2.columns) == 24}")
    
except Exception as e:
    print(f"Error reading SDN_DDOS_dataset.csv: {e}")

print("\n" + "=" * 80)
print("RECOMMENDATION")
print("=" * 80)

