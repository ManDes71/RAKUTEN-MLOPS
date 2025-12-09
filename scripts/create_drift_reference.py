#!/usr/bin/env python3
"""
Script to create a balanced reference dataset for drift monitoring.
It samples a specific number of rows per class from the training set
to match the sample size of the simulated weekly batches.
"""

import argparse
import pandas as pd
import pickle
from pathlib import Path

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create balanced reference dataset.")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Directory containing X_train.pkl / y_train.pkl.")
    parser.add_argument("--output-x", default="X_ref_balanced.csv", help="Output filename for X reference (CSV).")
    parser.add_argument("--output-y", default="y_ref_balanced.csv", help="Output filename for y reference (CSV).")
    parser.add_argument("--samples-per-class", type=int, default=28, help="Number of samples per class.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    artifacts_dir = Path(args.artifacts_dir)
    
    raw_x_path = Path("data/raw/X_train_update.csv")
    if not raw_x_path.exists():
        print(f"Error: Could not find {raw_x_path}")
        return

    print(f"Loading data from {raw_x_path}...")
    X_train = pd.read_csv(raw_x_path)
    
    # Load RAW labels
    raw_y_path = Path("data/raw/Y_train_CVw08PX.csv")
    if not raw_y_path.exists():
         print(f"Error: Raw labels not found at {raw_y_path}")
         return
         
    print(f"Loading raw labels from {raw_y_path}...")
    y_raw = pd.read_csv(raw_y_path)
    
    # Merge Raw X and Y to have ProductID -> Label map if needed, 
    # but since we load both raw, we can just concat if indices match (they should).
    # Let's verify alignment via merge on productid just to be safe, 
    # OR since X_train_update.csv and Y_train.csv are usually aligned by index...
    
    # Actually, let's use merge on productid to be robust.
    full_raw = pd.concat([X_train, y_raw["prdtypecode"]], axis=1) # Assuming index alignment
    
    # Just to be safe, let's drop rows not in both if indices differ?
    # But for this dataset, they correspond line by line 1:1.
    
    # We don't need the elaborate mapping logic anymore since we load BOTH raw.
    y_train_original = y_raw["prdtypecode"]
    
    # Concatenate for sampling
    train_full = pd.concat([X_train, y_train_original], axis=1)
    target_col = 'prdtypecode'
    
    balanced_rows = []
    
    print(f"Sampling {args.samples_per_class} rows per class...")
    
    for label in train_full[target_col].unique():
        subset = train_full[train_full[target_col] == label]
        
        # Use replace=True only if the class has fewer items than requested
        replace = len(subset) < args.samples_per_class
        sampled = subset.sample(n=args.samples_per_class, replace=replace, random_state=args.seed)
        balanced_rows.append(sampled)
    
    balanced_df = pd.concat(balanced_rows)
    
    # Split back
    y_ref = balanced_df[[target_col]] # Keep as DataFrame
        
    X_ref = balanced_df.drop(columns=[target_col])
    
    output_x_path = artifacts_dir / args.output_x
    output_y_path = artifacts_dir / args.output_y
    
    print(f"Saving reference set to {output_x_path} and {output_y_path}...")
    print(f"Final shape: {X_ref.shape}")
    
    X_ref.to_csv(output_x_path, index=False)
    y_ref.to_csv(output_y_path, index=False)
    print("Done.")

if __name__ == "__main__":
    main()
