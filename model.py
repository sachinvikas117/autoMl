"""
Model Selection and Hyperparameter Tuning Module

This module provides automated model selection and hyperparameter tuning capabilities
for classification tasks. It supports multiple machine learning algorithms including
traditional scikit-learn models and gradient boosting frameworks (XGBoost, LightGBM, CatBoost).

The Model class implements a comprehensive workflow:
1. Baseline model evaluation
2. Multi-model training and comparison
3. Top model selection for hyperparameter tuning
4. Randomized search for hyperparameter optimization
5. Best model selection based on cross-validation scores
"""

from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from ensemble_builder import EnsembleBuilder
from model_config import get_models, get_param_spaces, get_param_spacesGrid, SEARCH_TYPE
from sklearn.ensemble import VotingClassifier
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')
# Suppress LightGBM warnings using environment variable
import os
os.environ['LIGHTGBM_EXEC'] = ''


class Model:
    """
    Automated Model Selection and Hyperparameter Tuning Class
    
    This class provides an end-to-end solution for model selection and optimization.
    It supports 8 different machine learning algorithms with automated hyperparameter
    tuning using randomized search and grid search.
    
    Supported Models:
    - Logistic Regression: Linear classification model
    - Random Forest: Ensemble of decision trees
    - Gradient Boosting: Sequential ensemble method
    - SVC (Support Vector Classifier): Kernel-based classifier
    - KNN (K-Nearest Neighbors): Instance-based learning
    - XGBoost: Gradient boosting framework with regularization
    - LightGBM: Fast gradient boosting framework
    - CatBoost: Gradient boosting with categorical feature handling
    
    Attributes:
        X_train: Training feature data
        Y_train: Training target labels
        X_test: Test feature data
        Y_test: Test target labels
        model: Dictionary of initialized models for baseline evaluation
        param_spaces: Dictionary of hyperparameter search spaces for each model
    """
    def __init__(self, X_train, Y_train, X_test, Y_test):
        """
        Initialize the Model class with training and test data.
        
        Args:
            X_train: Training feature matrix (pandas DataFrame or numpy array)
            Y_train: Training target vector (pandas Series or numpy array)
            X_test: Test feature matrix (pandas DataFrame or numpy array)
            Y_test: Test target vector (pandas Series or numpy array)
        """
        self.X_train = X_train
        self.Y_train = Y_train
        self.X_test = X_test
        self.Y_test = Y_test
        self.model = get_models()
        self.param_spaces = get_param_spaces()
        self.param_spacesGrid = get_param_spacesGrid()
    
    def apply_model(self):
        """
        Main workflow method that orchestrates the entire model selection and tuning process.
        
        Workflow:
        1. Evaluate baseline model (Logistic Regression) performance
        2. If baseline score > 0.7, proceed with full pipeline:
           - Train all models and evaluate baseline performance
           - Select top N models for hyperparameter tuning
           - Perform randomized search on selected models
           - Return tuning results
        
        The baseline threshold (0.7) ensures that only datasets with reasonable
        baseline performance proceed to expensive hyperparameter tuning.
        """
        baseline_scores = self.baseline()
        if baseline_scores > 0.7:
            results = self.model_training()
            print(f"Results: {results}")
            models_to_tune = self.select_models_to_tune(n_models=4)
            print(f"Models to tune: {models_to_tune}")
            models = {}
            for model_name_tuple in models_to_tune:
                model_name = model_name_tuple[0]  # Extract model name string
                search_type = SEARCH_TYPE[model_name]
                if search_type == "random":
                    best_estimator, best_score = self.tune_models(model_name)
                elif search_type == "grid":
                    best_estimator, best_score = self.tune_best_model(model_name)
                # Store as (estimator, score) tuple
                models[model_name] = (best_estimator, best_score)
            print(f"Results: {results}")
            return models
        
                            # Sort by score (second element of the tuple value)
            
          
        

        else:
            print("Baseline model is not good enough, please try again with more features or a different model")

    def baseline(self):
        """
        Evaluate baseline model performance using Logistic Regression.
        
        This method provides a quick sanity check to determine if the dataset
        has sufficient signal for machine learning. A low baseline score (<0.7)
        may indicate data quality issues or the need for feature engineering.
        
        Returns:
            float: Baseline model accuracy score on test set
        """
        baseline_model = LogisticRegression(max_iter=500)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            baseline_model.fit(self.X_train, self.Y_train)
        baseline_scores = baseline_model.score(self.X_test, self.Y_test)
        return baseline_scores
    
    def model_training(self):
        """
        Train all models with default hyperparameters and evaluate performance.
        
        This method provides a quick comparison of all available models using
        their default configurations. Results are printed and can be used to
        identify which models show promise for further hyperparameter tuning.
        
        The method trains 8 models:
        - Logistic Regression, Random Forest, Gradient Boosting
        - SVC, KNN, XGBoost, LightGBM, CatBoost
        
        Prints:
            Model name and accuracy score for each model
        """
        results = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for model_name, model in self.model.items():
                model.fit(self.X_train, self.Y_train)
                model_score = model.score(self.X_test, self.Y_test)
                results[model_name] = model_score
                print(f"{model_name}: {model_score}")
            return results

    def select_models_to_tune(self, n_models=4):
        """
        Select top N models based on default hyperparameter performance.
        
        This method evaluates all models with default settings and selects
        the top performers for expensive hyperparameter tuning. This approach
        saves computational resources by focusing tuning efforts on promising models.
        
        Args:
            n_models (int): Number of top models to select for tuning (default: 3)
        
        Returns:
            list: List of tuples (model_name, score) sorted by performance (descending)
        """
        results = {
            model_name: model.score(self.X_test, self.Y_test)
            for model_name, model in self.model.items()
        }
        sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:n_models]
    
    def tune_models(self, model_name, cv=3, n_iter=20):
        """
        Perform hyperparameter tuning using Randomized Search Cross-Validation.
        
        This method uses RandomizedSearchCV to efficiently explore the hyperparameter
        space. Randomized search is faster than grid search and often finds good
        hyperparameters with fewer iterations.
        
        Args:
            model_name: Name of the model to tune (must exist in param_spaces)
            cv (int): Number of cross-validation folds (default: 3)
            n_iter (int): Number of hyperparameter combinations to try (default: 20)
        
        Returns:
            tuple: (best_estimator, best_cv_score) from cross-validation
        
        Note:
            The best_score_ is the mean cross-validation score, not test set score.
            This prevents overfitting by using CV instead of test set for selection.
        """
        print(f"Tuning {model_name}...")
        space = self.param_spaces[model_name]
        model = space["model"]
        params = space["params"]

        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=params,
            n_iter=n_iter,
            cv=cv,
            scoring="accuracy",
            random_state=42,
            verbose=0,
            n_jobs=-1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(self.X_train, self.Y_train)
        print(f"Best score for {model_name}: {search.best_score_}")
        return search.best_estimator_, search.best_score_

    def select_best_model(self, results):
        """
        Select the best model from tuning results based on cross-validation scores.
        
        This method compares the cross-validation scores from hyperparameter tuning
        and selects the model with the highest score. The results dictionary should
        contain model names as keys and their best CV scores as values.
        
        Args:
            results (dict): Dictionary mapping model names to their best CV scores
        
        Returns:
            tuple: (best_model_name, best_score) - The model with highest CV score
        """
        print(f"Selecting best model...", results)
        best_model = None
        best_score1 = 0
        for model_name, best_score in results.items():
            best_score = float(best_score)
            if best_score > best_score1:
                best_score1 = best_score
                best_model = model_name
        return best_model, best_score1

    def tune_best_model(self, model_name):
        """
        Perform exhaustive grid search on the best model for fine-tuning.
        
        After identifying the best model from randomized search, this method
        performs a more thorough grid search with 5-fold CV. Grid search explores
        all combinations in the parameter space, providing the optimal hyperparameters.
        
        Args:
            model_name: Name of the best model to fine-tune (must exist in param_spaces)
        
        Returns:
            tuple: (model_name, best_cv_score) from exhaustive grid search
        
        Note:
            Grid search is computationally expensive. Use this method only on the
            final best model after initial screening with randomized search.
        """
        print(f"Tuning best model: {model_name} ...")
        space = self.param_spacesGrid[model_name]
        model = space["model"]
        params = space["params"]
        grid = GridSearchCV(
            estimator=model, param_grid=params, cv=5, scoring="accuracy", n_jobs=-1
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            grid.fit(self.X_train, self.Y_train)
        print(f"Best score:{model_name}- {grid.best_score_}")
        return grid.best_estimator_, grid.best_score_

    