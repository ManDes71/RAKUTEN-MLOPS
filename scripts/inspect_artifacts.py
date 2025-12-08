import pickle
import pandas as pd
import os
from collections import Counter

ARTIFACTS_DIR = "artifacts"

def inspect_pkl(filename):
    path = os.path.join(ARTIFACTS_DIR, filename)
    print(f"\n{'='*20} {filename} {'='*20}")
    
    if not os.path.exists(path):
        print(f"❌ File not found: {path}")
        return

    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
            
        print(f"Type: {type(data)}")
        
        if isinstance(data, pd.DataFrame):
            print(f"Shape: {data.shape}")
            print(f"Columns: {list(data.columns)}")
            print("-" * 10 + " Head " + "-" * 10)
            print(data.head(3))
            
        elif isinstance(data, pd.Series):
            print(f"Shape: {data.shape}")
            print("-" * 10 + " Distribution (Top 5) " + "-" * 10)
            print(data.value_counts().head(5))
            
        else:
            print(f"Content: {data}")
            
    except Exception as e:
        print(f"❌ Error loading: {e}")

if __name__ == "__main__":
    files = ["X_train.pkl", "y_train.pkl", "X_val.pkl", "y_val.pkl"]
    for f in files:
        inspect_pkl(f)
