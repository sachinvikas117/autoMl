"""
Ensemble Building Module

This module provides functionality for creating and evaluating ensemble models
that combine multiple base models to improve predictive performance. It supports
both voting and stacking ensemble methods with intelligent model selection.

The EnsembleBuilder class implements:
1. Model filtering by performance score
2. Correlation-based model pruning to reduce redundancy
3. Voting classifier construction (hard/soft voting)
4. Stacking classifier construction with meta-learner
5. Comprehensive ensemble evaluation and comparison

Key Features:
- Automatic selection of top-performing models
- Removal of highly correlated models to improve diversity
- Support for both voting and stacking ensembles
- Automatic voting type selection (hard vs soft)
- Flexible meta-learner selection for stacking
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.base import clone
import warnings

# Suppress all warnings globally
warnings.filterwarnings('ignore')

# Suppress LightGBM warnings using environment variable
import os
os.environ['LIGHTGBM_EXEC'] = ''

# Optional: try to import XGBoost for meta-learner fallback
try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False


class EnsembleBuilder:
    """
    Build and evaluate ensemble models from base models.
    
    This class creates ensemble models by combining multiple base models using
    voting or stacking strategies. It intelligently selects models based on
    performance and removes redundant (highly correlated) models to improve
    ensemble diversity and performance.
    
    Attributes:
        best_models (dict): Dictionary of base models with their scores
            Format: {model_name: (fitted_model, score)}
        top_n (int): Maximum number of models to include in ensemble (default: 3)
        score_margin (float): Maximum score difference from best model to include (default: 0.05)
        corr_threshold (float): Correlation threshold for model pruning (default: 0.95)
        prefer_stacking_if_ge (int): Prefer stacking if number of models >= this value (default: 3)
        sorted_models (list): Models sorted by score in descending order
    
    Examples:
        >>> best_models = {'XGBoost': (xgb_model, 0.85), 'LGBM': (lgbm_model, 0.84)}
        >>> builder = EnsembleBuilder(best_models, top_n=3, score_margin=0.05)
        >>> results = builder.create_and_evaluate(X_train, y_train, X_val, y_val)
        >>> best_ensemble = results['best']['model']
    """
    def __init__(self, best_models, top_n=3, score_margin=0.05, corr_threshold=0.95, prefer_stacking_if_ge=3):
        """
        Initialize the EnsembleBuilder with base models and configuration.
        
        Args:
            best_models (dict): Dictionary of base models with scores
                Format: {model_name: (fitted_model, score)}
            top_n (int): Maximum number of models to include in ensemble (default: 3)
            score_margin (float): Maximum score difference from best model to include (default: 0.05)
            corr_threshold (float): Correlation threshold for model pruning (default: 0.95)
            prefer_stacking_if_ge (int): Prefer stacking if number of models >= this value (default: 3)
        """
        print(f"Best models: {best_models}")
        self.best_models = best_models
        self.top_n = top_n
        self.score_margin = score_margin
        self.corr_threshold = corr_threshold
        self.prefer_stacking_if_ge = prefer_stacking_if_ge
        self.sorted_models = sorted(
            best_models.items(),
            key=lambda x: x[1][1],
            reverse=True
        )

    def _filter_by_score(self):
        """
        Filter models by score margin and top N limit.
        
        Selects models that are within score_margin of the best model's score,
        up to top_n models.
        
        Returns:
            list: List of tuples (name, (model, score)) for selected models
        """
        if not self.sorted_models:
            return []
        best_score = self.sorted_models[0][1][1]
        filtered = [
            (name, (model, score))
            for name, (model, score) in self.sorted_models
            if score >= best_score - self.score_margin
        ]
        return filtered[: self.top_n]

    def _drop_correlated(self, selected: List[Tuple[str, Tuple[object, float]]],
                         X_holdout, drop_by='score') -> List[Tuple[str, Tuple[object, float]]]:
        """
        Remove highly correlated models to improve ensemble diversity.
        
        Calculates correlation between model predictions on holdout set and
        removes models with correlation above corr_threshold. When two models
        are highly correlated, the lower-scoring one is removed.
        
        Args:
            selected: List of tuples (name, (estimator, score)) for selected models
            X_holdout: Feature matrix to generate predictions for correlation calculation
            drop_by: Strategy for dropping models ('score' drops lower-scoring model)
        
        Returns:
            list: Pruned list of models with correlated models removed
        """
        if len(selected) <= 1:
            return selected

        # Build matrix of predicted probabilities (use positive class). If proba missing, use predict()
        preds = {}
        for name, (est, score) in selected:
            try:
                if hasattr(est, "predict_proba"):
                    p = est.predict_proba(X_holdout)
                    # If binary: take column 1; else take mean of class probabilities (fallback)
                    if p.ndim == 2 and p.shape[1] >= 2:
                        preds[name] = p[:, 1]
                    else:
                        preds[name] = p.mean(axis=1)
                else:
                    preds[name] = est.predict(X_holdout)
            except Exception:
                # fallback: clone from best_models might not be fitted for the holdout; try predict anyway
                preds[name] = np.zeros(X_holdout.shape[0])

        names = list(preds.keys())
        P = np.vstack([preds[n] for n in names])  # shape (n_models, n_samples)

        # correlation matrix between model predictions (pearson)
        corr = np.corrcoef(P)
        to_keep = set(names)

        n = len(names)
        for i in range(n):
            for j in range(i + 1, n):
                if np.isnan(corr[i, j]):
                    continue
                if abs(corr[i, j]) >= self.corr_threshold:
                    name_i = names[i]; name_j = names[j]
                    score_i = dict(selected)[name_i][1]
                    score_j = dict(selected)[name_j][1]
                    # Drop the lower-scoring one (or the later)
                    if drop_by == 'score':
                        if score_i >= score_j:
                            if name_j in to_keep:
                                to_keep.remove(name_j)
                        else:
                            if name_i in to_keep:
                                to_keep.remove(name_i)
                    else:
                        # default: remove j
                        if name_j in to_keep:
                            to_keep.remove(name_j)

        pruned = [(n, dict(selected)[n]) for n in names if n in to_keep]
        return pruned
    
    def _supports_proba(self, model):
        """
        Check if model supports probability predictions.
        
        Args:
            model: Model object to check
            
        Returns:
            bool: True if model has predict_proba method, False otherwise
        """
        return hasattr(model, "predict_proba")

    def _get_model_scores(self):
        """
        Extract scores from sorted models.
        
        Returns:
            list: List of model scores in descending order
        """
        scores = []
        for name, (model, score) in self.sorted_models:
            scores.append(score)
        return scores
    
    def _build_estimators(self, selected_models):
        """
        Build estimator list from selected models.
        
        Args:
            selected_models: List of tuples (name, (estimator, score))
        
        Returns:
            List of tuples (short_name, estimator) for sklearn ensemble
        """
        estimators = []
        for name, (model, score) in selected_models:
            short_name = name.lower().replace(" ", "_")
            # Clone the model to avoid modifying the original fitted model
            cloned_model = clone(model)
            estimators.append((short_name, cloned_model))
        return estimators
    
    def _build_estimators_list(self, selected_models):
        """
        Build estimator list for stacking classifier.
        
        Args:
            selected_models: List of tuples (name, (estimator, score))
        
        Returns:
            List of tuples (short_name, estimator) for sklearn ensemble
        """
        return self._build_estimators(selected_models)

    def build_voting_classifier(self, selected_models):
        """
        Build a voting classifier from selected models.
        
        Automatically selects hard or soft voting based on whether models
        support probability predictions. Soft voting uses probabilities,
        hard voting uses class predictions.
        
        Args:
            selected_models: List of tuples (name, (estimator, score))
        
        Returns:
            VotingClassifier: Fitted voting classifier
        """
        estimators = self._build_estimators(selected_models)
        if any(self._supports_proba(est) for _, est in estimators):
            voting = "soft"
        else:
            voting = "hard"
        voting_classifier = VotingClassifier(estimators=estimators, voting=voting)
        return voting_classifier

    def build_stacking_classifier(self, selected_models: List[Tuple[str, Tuple[object, float]]],
                       final_estimator: Optional[object] = None):
        """
        Build a stacking classifier from selected models.
        
        Uses selected models as base estimators and a meta-learner to combine
        their predictions. Defaults to XGBoost if available, otherwise LogisticRegression.
        
        Args:
            selected_models: List of tuples (name, (estimator, score))
            final_estimator: Optional meta-learner (defaults to XGBoost or LogisticRegression)
        
        Returns:
            StackingClassifier: Configured stacking classifier
        """
        estimators = self._build_estimators_list(selected_models)
        if final_estimator is None:
            # prefer XGBoost as meta if available, else LogisticRegression
            if _HAS_XGB:
                final_estimator = XGBClassifier(eval_metric="logloss", use_label_encoder=False)
            else:
                final_estimator = LogisticRegression(max_iter=500)
        stacking_clf = StackingClassifier(
            estimators=estimators,
            final_estimator=final_estimator,
            passthrough=True
        )
        return stacking_clf
    
    def create_and_evaluate(self, X_train, y_train, X_holdout, y_holdout, prefer='auto'):
        """
        Create and evaluate both voting and stacking ensembles.
        
        This is the main method that orchestrates the entire ensemble building process:
        1. Filters models by score margin and top N
        2. Prunes highly correlated models
        3. Builds both voting and stacking classifiers
        4. Trains and evaluates both ensembles
        5. Selects the best ensemble based on accuracy and AUC
        
        Args:
            X_train: Training feature matrix
            y_train: Training target vector
            X_holdout: Holdout/validation feature matrix for evaluation
            y_holdout: Holdout/validation target vector for evaluation
            prefer: Ensemble preference ('auto', 'voting', or 'stacking')
        
        Returns:
            dict: Dictionary containing:
                - 'filtered': Models after score filtering
                - 'pruned': Models after correlation pruning
                - 'results': Dictionary with 'voting' and 'stacking' results
                - 'best_key': Key of best ensemble ('voting' or 'stacking')
                - 'best': Best ensemble result with model, accuracy, and AUC
        """
        # 1. Filter models by score margin & top_n
        filtered = self._filter_by_score()  # list of (name, (est,score))
        print(f"Filtered: {filtered}")

        if not filtered:
            raise ValueError("No models passed the scoring threshold for ensemble.")

        # 2. Optionally prune correlated models using predictions on holdout
        pruned = self._drop_correlated(filtered, X_holdout)

        # 3. Build Voting and Stacking
        voting_clf = self.build_voting_classifier(pruned)
        stacking_clf = self.build_stacking_classifier(pruned)

        # 4. Train and evaluate both on holdout (fit on train then evaluate on holdout)
        # For safety, clone the estimators to avoid modifying originals
        voting = clone(voting_clf)
        stacking = clone(stacking_clf)

        # Fit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            voting.fit(X_train, y_train)
            stacking.fit(X_train, y_train)

        # Evaluate
        results = {}
        try:
            yv = voting.predict(X_holdout)
            acc_v = accuracy_score(y_holdout, yv)
            # if proba available compute auc
            if any(self._supports_proba(est) for _, est in voting.estimators):
                try:
                    prob = voting.predict_proba(X_holdout)[:, 1]
                    auc_v = roc_auc_score(y_holdout, prob)
                except Exception:
                    auc_v = None
            else:
                auc_v = None
        except Exception:
            acc_v = None
            auc_v = None

        try:
            ys = stacking.predict(X_holdout)
            acc_s = accuracy_score(y_holdout, ys)
            try:
                prob_s = stacking.predict_proba(X_holdout)[:, 1]
                auc_s = roc_auc_score(y_holdout, prob_s)
            except Exception:
                auc_s = None
        except Exception:
            acc_s = None
            auc_s = None

        results['voting'] = {'model': voting, 'accuracy': acc_v, 'auc': auc_v}
        results['stacking'] = {'model': stacking, 'accuracy': acc_s, 'auc': auc_s}
        # 5. Choose best
        # Prefer the model with higher accuracy; break ties by AUC
        best_key = None
        best_metric = -np.inf
        for k, info in results.items():
            if info['accuracy'] is None:
                continue
            metric = info['accuracy'] * 1.0
            # boost by auc if available
            if info['auc'] is not None:
                metric += 0.001 * info['auc']
            if metric > best_metric:
                best_metric = metric
                best_key = k

        best = results[best_key] if best_key else None
        return {
            'filtered': filtered,
            'pruned': pruned,
            'results': results,
            'best_key': best_key,
            'best': best
        }