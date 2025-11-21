"""
Data Loading Module

This module provides utilities for loading training and test datasets from CSV files.
It serves as a simple interface for data ingestion in the AutoML pipeline.

Functions:
    load_data_train: Load training dataset from CSV file
    load_data_test: Load test dataset from CSV file
"""

import pandas as pd


def load_data_train(file_path: str) -> pd.DataFrame:
    """
    Load training dataset from a CSV file.
    
    This function reads a CSV file and returns it as a pandas DataFrame.
    The training dataset typically contains both features and target variables.
    
    Args:
        file_path (str): Path to the CSV file containing training data
        
    Returns:
        pd.DataFrame: DataFrame containing the training data
        
    Examples:
        >>> train_data = load_data_train("train.csv")
        >>> print(train_data.shape)
        (800, 12)
    """
    df = pd.read_csv(file_path)
    return df


def load_data_test(file_path: str) -> pd.DataFrame:
    """
    Load test dataset from a CSV file.
    
    This function reads a CSV file and returns it as a pandas DataFrame.
    The test dataset typically contains only features (no target variable).
    
    Args:
        file_path (str): Path to the CSV file containing test data
        
    Returns:
        pd.DataFrame: DataFrame containing the test data
        
    Examples:
        >>> test_data = load_data_test("test.csv")
        >>> print(test_data.shape)
        (200, 11)
    """
    df = pd.read_csv(file_path)
    return df
    