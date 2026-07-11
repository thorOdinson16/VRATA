#!/usr/bin/env python3
"""Quick debug script to check parquet file contents."""

import pandas as pd
from pathlib import Path

canonical_path = Path("../../data/processed/care_canonical.parquet")
assignments_path = Path("../../data/processed/operator_assignments.parquet")

print("=" * 70)
print("CANONICAL DATASET")
print("=" * 70)
if canonical_path.exists():
    df_can = pd.read_parquet(canonical_path)
    print(f"Shape: {df_can.shape}")
    print(f"Columns: {df_can.columns.tolist()}")
    print(f"\nFirst 3 rows:")
    print(df_can.head(3))
else:
    print(f"FILE NOT FOUND: {canonical_path}")

print("\n" + "=" * 70)
print("ASSIGNMENTS DATASET")
print("=" * 70)
if assignments_path.exists():
    df_asgn = pd.read_parquet(assignments_path)
    print(f"Shape: {df_asgn.shape}")
    print(f"Columns: {df_asgn.columns.tolist()}")
    print(f"\nFirst 3 rows:")
    print(df_asgn.head(3))
else:
    print(f"FILE NOT FOUND: {assignments_path}")

print("\n" + "=" * 70)
print("ATTEMPTING MERGE")
print("=" * 70)
try:
    if canonical_path.exists() and assignments_path.exists():
        merged = df_can.merge(df_asgn, on="turbine_id", how="inner")
        print(f"Merge successful!")
        print(f"Merged shape: {merged.shape}")
        print(f"Merged columns: {merged.columns.tolist()}")
        print(f"\nFirst row: {merged.iloc[0].to_dict()}")
except Exception as e:
    print(f"Merge failed: {e}")
