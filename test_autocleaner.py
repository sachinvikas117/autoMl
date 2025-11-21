#!/usr/bin/env python3
"""
Test script to run AutoCleaner on Titanic dataset and print results.
"""

import pandas as pd
from autoCleaner import AutoCleaner

# Load the Titanic training data
print("=" * 80)
print("Loading Titanic Training Data")
print("=" * 80)
train_df = pd.read_csv("train.csv")
print(f"\nOriginal Training Data Shape: {train_df.shape}")
print(f"\nOriginal Training Data Info:")
print(train_df.info())
print(f"\nFirst 10 rows of original training data:")
print(train_df.head(10))
print(f"\nMissing values in original data:")
print(train_df.isnull().sum())

# Initialize and fit the AutoCleaner
print("\n" + "=" * 80)
print("Fitting AutoCleaner on Training Data")
print("=" * 80)
cleaner = AutoCleaner()
cleaner.fit(train_df)

# Print metadata learned during fit
print("\n" + "=" * 80)
print("Metadata Learned During Fit")
print("=" * 80)
metadata = cleaner.get_metadata()
print(f"\nColumn Types:")
for col_type, cols in metadata["column_types"].items():
    if cols:
        print(f"  {col_type}: {cols}")

print(f"\nDropped Columns: {metadata['dropped_columns']}")
print(f"\nNumeric Medians (for missing value imputation):")
for col, median in metadata["numeric_medians"].items():
    print(f"  {col}: {median}")

print(f"\nCategorical Modes (for missing value imputation):")
for col, mode in metadata["categorical_modes"].items():
    print(f"  {col}: {mode}")

print(f"\nOutlier Bounds (IQR method):")
for col, (lower, upper) in metadata["outlier_columns"].items():
    print(f"  {col}: [{lower:.2f}, {upper:.2f}]")

# Transform the training data
print("\n" + "=" * 80)
print("Transformed Training Data")
print("=" * 80)
cleaned_train = cleaner.transform(train_df)
print(f"\nCleaned Training Data Shape: {cleaned_train.shape}")
print(f"\nCleaned Training Data Info:")
print(cleaned_train.info())
print(f"\nFirst 10 rows of cleaned training data:")
print(cleaned_train.head(10))
print(f"\nMissing values in cleaned data:")
print(cleaned_train.isnull().sum())

# Load and transform test data
print("\n" + "=" * 80)
print("Loading and Transforming Titanic Test Data")
print("=" * 80)
test_df = pd.read_csv("test.csv")
print(f"\nOriginal Test Data Shape: {test_df.shape}")
print(f"\nOriginal Test Data Info:")
print(test_df.info())
print(f"\nFirst 10 rows of original test data:")
print(test_df.head(10))
print(f"\nMissing values in original test data:")
print(test_df.isnull().sum())

# Transform test data
cleaned_test = cleaner.transform(test_df)
print(f"\nCleaned Test Data Shape: {cleaned_test.shape}")
print(f"\nCleaned Test Data Info:")
print(cleaned_test.info())
print(f"\nFirst 10 rows of cleaned test data:")
print(cleaned_test.head(10))
print(f"\nMissing values in cleaned test data:")
print(cleaned_test.isnull().sum())

print("\n" + "=" * 80)
print("Summary")
print("=" * 80)
print(f"Training data: {train_df.shape[0]} rows, {train_df.shape[1]} columns -> {cleaned_train.shape[0]} rows, {cleaned_train.shape[1]} columns")
print(f"Test data: {test_df.shape[0]} rows, {test_df.shape[1]} columns -> {cleaned_test.shape[0]} rows, {cleaned_test.shape[1]} columns")
print(f"Columns dropped: {len(metadata['dropped_columns'])} columns")
print(f"  - {metadata['dropped_columns']}")

