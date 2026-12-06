# Step 1: Data Inspection & Cleaning -- Keep All Rows & Document
import os
import pandas as pd

# load raw dataset
input_path = os.path.join("Original data", "Dry_Bean_Dataset.xlsx")
df = pd.read_excel(input_path)
print(f"loaded dataset shape: {df.shape}")

# assign 1-based sample_id to preserve original row order
if "sample_id" not in df.columns:
    df.insert(0, "sample_id", range(1, len(df) + 1))

# isolate target class column to prevent leakage
if "Class" in df.columns:
    df = df.drop(columns=["Class"])

feature_cols = [col for col in df.columns if col != "sample_id"]

# audit missing values
missing_total = df[feature_cols].isnull().sum().sum()
print(f"total missing values: {missing_total}")

# audit exact duplicate feature rows (retaining all rows per design)
duplicate_count = df.duplicated(subset=feature_cols).sum()
print(f"exact duplicate rows found (retained): {duplicate_count}")

# audit summary statistics for skewness and extreme ranges
summary = df[feature_cols].describe().T[["min", "50%", "mean", "max", "std"]]
print("\nfeature summary statistics:")
print(summary.round(4))

# verification checks without assert
print("\nrunning verification checks:")
print(f"row count matches 13611: {len(df) == 13611}")
print(f"feature count matches 16: {len(feature_cols) == 16}")
print(f"class column removed: {'Class' not in df.columns}")
print(f"sample_id range is 1 to {df['sample_id'].iloc[-1]}: {df['sample_id'].iloc[0] == 1 and df['sample_id'].iloc[-1] == 13611}")

# save cleaned dataset for downstream scripts
os.makedirs("results", exist_ok=True)
output_path = os.path.join("results", "clean_beans.csv")
df.to_csv(output_path, index=False)
print(f"\nsaved cleaned features to {output_path}")

'''
to run, use command in terminal:

../.venv/bin/python scripts/step1.py

'''