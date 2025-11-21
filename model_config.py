"""
Model Configuration Module

This module contains the model definitions and hyperparameter search spaces
for all supported machine learning algorithms. It provides a centralized
configuration that can be easily modified or extended.

Models included:
- Traditional scikit-learn models (Logistic Regression, Random Forest, etc.)
- Gradient boosting frameworks (XGBoost, LightGBM, CatBoost)
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from scipy.stats import loguniform, uniform
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


def get_models():
    """
    Get dictionary of initialized models for baseline evaluation.
    
    Returns:
        dict: Dictionary mapping model names to initialized model instances
    """
    return {
        "Logistic Regression": LogisticRegression(max_iter=500),
        "Random Forest": RandomForestClassifier(),
        "Gradient Boosting": GradientBoostingClassifier(),
        "SVC": SVC(),
        "KNN": KNeighborsClassifier(),
        "XGBoost": XGBClassifier(
            eval_metric="logloss", random_state=42, n_jobs=-1
        ),
        "LGBM": LGBMClassifier(
            boosting_type="gbdt", objective="binary", random_state=42, n_jobs=-1, verbose=-1
        ),
        "CatBoost": CatBoostClassifier(
            verbose=0, random_state=42, thread_count=-1
        ),
    }


def get_param_spaces():
    """
    Get dictionary of hyperparameter search spaces for each model.
    
    Each entry contains:
    - "model": The model instance to use for hyperparameter tuning
    - "params": Dictionary of hyperparameters and their search spaces
    
    Returns:
        dict: Dictionary mapping model names to their hyperparameter configurations
    """
    return {
        "SVC": {
            "model": SVC(probability=True),
            "params": {
                "C": loguniform(1e-3, 1e3),
                "gamma": loguniform(1e-4, 1e-1),
                "kernel": ["rbf", "poly", "sigmoid"],
            },
        },
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=1000),
            "params": {
                "C": loguniform(1e-3, 1e3),
                "penalty": ["l2"],
            },
        },
        "Random Forest": {
            "model": RandomForestClassifier(),
            "params": {
                "n_estimators": [100, 200, 300],
                "max_depth": [None, 5, 10, 20],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        },
        "Gradient Boosting": {
            "model": GradientBoostingClassifier(),
            "params": {
                "n_estimators": [100, 200],
                "learning_rate": uniform(0.01, 0.3),
                "max_depth": [2, 3, 4],
            },
        },
        "XGBoost": {
            "model": XGBClassifier(
                eval_metric="logloss",  # required in older versions
                random_state=42,
            ),
            "params": {
                "n_estimators": [100, 200, 300],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [3, 5, 7],
                "subsample": [0.7, 0.9, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0],
            },
        },
        "LGBM": {
            "model": LGBMClassifier(
                boosting_type="gbdt", objective="binary", random_state=42, verbose=-1
            ),
            "params": {
                "n_estimators": [100, 200, 300],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [-1, 5, 10],
                "num_leaves": [31, 50, 80],
                "subsample": [0.7, 0.9, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0],
            },
        },
        "CatBoost": {
            "model": CatBoostClassifier(verbose=0, random_state=42),
            "params": {
                "iterations": [200, 400, 600],
                "depth": [3, 5, 7, 9],
                "learning_rate": [0.01, 0.05, 0.1],
                "l2_leaf_reg": [1, 3, 5, 7],
            },
        },
    }



def get_param_spacesGrid():
    """
    Get dictionary of hyperparameter search spaces for each model.
    
    Each entry contains:
    - "model": The model instance to use for hyperparameter tuning
    - "params": Dictionary of hyperparameters and their search spaces
    
    Returns:
        dict: Dictionary mapping model names to their hyperparameter configurations
    """
    return {
        "SVC": {
            "model": SVC(probability=True),
            "params": {
                "C": [0.001, 0.01, 0.1, 1, 10, 100],
                "gamma": [0.0001, 0.001, 0.01, 0.1],
                "kernel": ["rbf", "poly", "sigmoid"],
            },
        },
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=1000),
            "params": {
                "C": [0.001, 0.01, 0.1, 1, 10, 100],
                "penalty": ["l2"],
            },
        },
        "Random Forest": {
            "model": RandomForestClassifier(),
            "params": {
                "n_estimators": [100, 200, 300],
                "max_depth": [None, 5, 10, 20],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        },
        "Gradient Boosting": {
            "model": GradientBoostingClassifier(),
            "params": {
                "n_estimators": [100, 200],
                "learning_rate":  [0.01, 0.05, 0.1, 0.2, 0.3],
                "max_depth": [2, 3, 4],
            },
        },
        "XGBoost": {
            "model": XGBClassifier(
                eval_metric="logloss",  # required in older versions
                random_state=42,
            ),
            "params": {
                "n_estimators": [100, 200, 300],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [3, 5, 7],
                "subsample": [0.7, 0.9, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0],
            },
        },
        "LGBM": {
            "model": LGBMClassifier(
                boosting_type="gbdt", objective="binary", random_state=42, verbose=-1
            ),
            "params": {
                "n_estimators": [100, 200, 300],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [-1, 5, 10],
                "num_leaves": [31, 50, 80],
                "subsample": [0.7, 0.9, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0],
            },
        },
        "CatBoost": {
            "model": CatBoostClassifier(verbose=0, random_state=42),
            "params": {
                "iterations": [200, 400, 600],
                "depth": [3, 5, 7, 9],
                "learning_rate": [0.01, 0.05, 0.1],
                "l2_leaf_reg": [1, 3, 5, 7],
            },
        },
    }


SEARCH_TYPE = {
    "SVC": "random",
    "Logistic Regression": "random",
    "Random Forest": "grid",
    "Gradient Boosting": "random",
    "XGBoost": "grid",
    "LGBM": "grid",
    "CatBoost": "grid"
}