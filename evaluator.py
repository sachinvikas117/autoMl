"""
Model Evaluation Module

This module provides functionality for evaluating and comparing machine learning
models. It maintains a leaderboard of model performance and implements intelligent
model selection logic to choose between base models and ensemble models.

The Evaluator class tracks:
- Model accuracy scores
- ROC AUC scores (when available)
- Model comparison and selection logic
- Leaderboard generation and ranking

Key Features:
- Automatic model evaluation on validation sets
- Support for both accuracy and AUC metrics
- Intelligent final model selection between base and ensemble models
- Minimum improvement threshold for ensemble selection
- Comprehensive leaderboard with sorted results
"""

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from dataclasses import dataclass


@dataclass
class ModelResult:
    """
    Data class to store model evaluation results.
    
    Attributes:
        name (str): Name/identifier of the model
        model (object): The fitted model object
        accuracy (float): Accuracy score on validation set
        auc (float, optional): ROC AUC score on validation set (if available)
    """
    name: str
    model: object
    accuracy: float
    auc: float = None


class Evaluator:
    """
    Model evaluator and selector for comparing base and ensemble models.
    
    This class maintains a leaderboard of model performance and provides
    intelligent selection logic to choose the best model between base models
    and ensemble models. It considers both accuracy and AUC metrics when
    making selection decisions.
    
    Attributes:
        X_train: Training feature data
        Y_train: Training target labels
        X_test: Test feature data (used for evaluation)
        Y_test: Test target labels (used for evaluation)
        min_score (float): Minimum improvement threshold for selecting ensemble over base model
        leaderboard (list): List of ModelResult objects sorted by performance
    
    Examples:
        >>> evaluator = Evaluator(X_train, y_train, X_test, y_test, min_score=0.01)
        >>> evaluator.add_result('XGBoost', xgb_model, X_val, y_val)
        >>> evaluator.add_result('Voting Ensemble', voting_model, X_val, y_val)
        >>> leaderboard = evaluator.get_leaderboard()
        >>> best_model = evaluator.choose_final_model(base_result, ensemble_result)
    """
    def __init__(self, X_train, Y_train, X_test, Y_test, min_score):
        """
        Initialize the Evaluator with training/test data and minimum score threshold.
        
        Args:
            X_train: Training feature matrix
            Y_train: Training target vector
            X_test: Test feature matrix (for evaluation)
            Y_test: Test target vector (for evaluation)
            min_score (float): Minimum improvement threshold for ensemble selection
        """
        self.X_train = X_train
        self.Y_train = Y_train
        self.X_test = X_test
        self.Y_test = Y_test
        self.min_score = min_score
        self.leaderboard = []

    def add_result(self, name: str, model, X_val, y_val):
        """
        Add a model evaluation result to the leaderboard.
        
        Evaluates the model on the validation set and stores the results
        (accuracy and optionally AUC) in the leaderboard.
        
        Args:
            name (str): Name/identifier for the model
            model: Fitted model object with predict() method
            X_val: Validation feature matrix
            y_val: Validation target vector
        """
        try:
            preds = model.predict(X_val)
            acc = accuracy_score(y_val, preds)

            try:
                prob = model.predict_proba(X_val)[:, 1]
                auc = roc_auc_score(y_val, prob)
            except Exception:
                auc = None

            self.leaderboard.append(ModelResult(name, model, acc, auc))

        except Exception as e:
            print(f"[WARN] Model {name} failed validation: {e}")
    
    def choose_final_model(self, base_result: ModelResult, ensemble_result: ModelResult):
        """
        Returns final selected model based on:
        - accuracy comparison
        - minimum gain required
        - AUC as secondary metric
        """

        print("\n================ Final Model Selection ================\n")
        print(f"Best Base Model    : {base_result.name} | Acc = {base_result.accuracy:.4f}")
        print(f"Best Ensemble Model: {ensemble_result.name} | Acc = {ensemble_result.accuracy:.4f}")

        # If ensemble accuracy is None → pick base model
        if ensemble_result.accuracy is None:
            print("\nEnsemble invalid → Choosing base model.")
            return base_result

        acc_gain = ensemble_result.accuracy - base_result.accuracy
        print(f"\nAccuracy Gain from Ensemble: {acc_gain:.4f}")

        # Rule 1: Ensemble must outperform base model by at least min_score
        if acc_gain >= self.min_score:
            print(f"\n✔ Ensemble is better by {acc_gain:.4f} → SELECT ENSEMBLE")
            return ensemble_result

        # Rule 2: If accuracy is close but ensemble AUC is much better
        if (ensemble_result.auc is not None and base_result.auc is not None):
            auc_gain = ensemble_result.auc - base_result.auc
            if auc_gain > 0.03:
                print(f"\n✔ Ensemble has significantly better AUC → SELECT ENSEMBLE")
                return ensemble_result
        print(f"\n✘ Ensemble not significantly better → SELECT BASE MODEL")
        return base_result

    def get_leaderboard(self):
        """
        Get the leaderboard sorted by accuracy in descending order.
        
        Returns:
            list: List of ModelResult objects sorted by accuracy (best first)
        """
        return sorted(self.leaderboard, key=lambda x: x.accuracy, reverse=True)