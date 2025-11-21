from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.utils.multiclass import type_of_target
import pandas as pd
import numpy as np


class FeatureSelection:
    """
    Automatic feature selection class that combines multiple feature selection techniques.
    
    This class performs comprehensive feature selection using:
    1. Variance threshold filtering (removes low variance features)
    2. Correlation-based filtering (removes highly correlated features)
    3. Random Forest importance scoring (automatically detects classification/regression)
    4. Mutual Information scoring (automatically detects classification/regression)
    5. Combined scoring (weighted combination of RF and MI scores)
    
    The selection process follows a pipeline approach where features are progressively
    filtered and then scored to provide a ranked list of feature importances.
    
    The class automatically detects whether the problem is classification or regression
    based on the target variable type and uses appropriate models accordingly.
    
    Attributes:
    -----------
    df : pd.DataFrame
        The input dataframe containing features
    y : pd.Series
        The target variable for supervised feature selection
    problem_type : str
        Either 'classification' or 'regression' (automatically detected)
    rf_importances : pd.Series
        Feature importances from Random Forest (set after selection())
    mi_importances : pd.Series
        Feature importances from Mutual Information (set after selection())
    combined_importances : pd.Series
        Combined weighted feature importances (set after selection())
    
    Examples:
    --------
    >>> selector = FeatureSelection(X_train, y_train)
    >>> feature_scores = selector.selection()
    >>> top_features = feature_scores.head(20).index.tolist()
    """
    def __init__(self, df: pd.DataFrame, y: pd.Series):
        """
        Initialize FeatureSelection with input data and target variable.
        
        Automatically detects whether the problem is classification or regression
        based on the target variable type.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe containing features to select from
        y : pd.Series
            Target variable for supervised feature selection methods
        """
        self.df = df
        self.y = y
        # Detect problem type (classification or regression)
        self.problem_type = self._detect_problem_type()
    
    def _detect_problem_type(self) -> str:
        """
        Detect whether the problem is classification or regression.
        
        Returns:
        --------
        str
            'classification' or 'regression'
        """
        target_type = type_of_target(self.y)
        if target_type in ['binary', 'multiclass']:
            return 'classification'
        else:
            return 'regression'
    
    def selection(self) -> pd.Series:
        """
        Perform comprehensive feature selection pipeline.
        
        This method executes the complete feature selection process:
        1. Removes low variance features (threshold=0.01)
        2. Removes highly correlated features (threshold=0.9)
        3. Computes Random Forest feature importances
        4. Computes Mutual Information feature importances
        5. Combines both scores with weighted average (70% RF, 30% MI)
        
        Returns:
        --------
        pd.Series
            Combined feature importances sorted in descending order.
            Higher scores indicate more important features.
        
        Examples:
        --------
        >>> selector = FeatureSelection(X_train, y_train)
        >>> scores = selector.selection()
        >>> top_10_features = scores.head(10).index.tolist()
        """
        self.df, _ = self._remove_low_variance_features(threshold=0.01)
        self.df, _ = self._remove_highly_correlated_features(threshold=0.9)
        self.rf_importances = self._select_features_by_importance()
        self.mi_importances = self._get_mutual_info_features()
        self.combined_importances = self._combine_score(self.rf_importances, self.mi_importances)
        return self.combined_importances

    def _remove_low_variance_features(self, threshold: float) -> tuple[pd.DataFrame, list]:
        """
        Remove features with variance below the specified threshold.
        
        Low variance features contain little information and are typically
        not useful for machine learning models.
        
        Parameters:
        -----------
        threshold : float
            Features with variance below this threshold will be removed.
            Default is 0.01.
        
        Returns:
        --------
        tuple[pd.DataFrame, list]
            Tuple containing:
            - Filtered dataframe with low variance features removed
            - List of removed feature names
        """
        selector = VarianceThreshold(threshold=threshold)
        selector.fit(self.df)
        kept_features = self.df.columns[selector.get_support()].tolist()
        removed_features = list(set(self.df.columns) - set(kept_features))
        return self.df[kept_features], removed_features

    def _remove_highly_correlated_features(self, threshold: float) -> tuple[pd.DataFrame, list]:
        """
        Remove highly correlated features to reduce redundancy.
        
        When two features are highly correlated, they provide similar information.
        This method keeps one feature and removes the others to avoid multicollinearity.
        
        Parameters:
        -----------
        threshold : float
            Correlation threshold above which features are considered highly correlated.
            Default is 0.9. Features with correlation > threshold will be removed.
        
        Returns:
        --------
        tuple[pd.DataFrame, list]
            Tuple containing:
            - Filtered dataframe with highly correlated features removed
            - List of dropped feature names
        """
        corr_matrix = self.df.corr(numeric_only=True).abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
        X_filtered = self.df.drop(columns=to_drop)
        return X_filtered, to_drop
    
    def _select_features_by_importance(self) -> pd.Series:
        """
        Compute feature importances using Random Forest.
        
        Automatically uses RandomForestClassifier for classification tasks
        or RandomForestRegressor for regression tasks. Extracts feature importances
        based on how much each feature contributes to reducing impurity in the decision trees.
        
        Returns:
        --------
        pd.Series
            Feature importances sorted in descending order.
            Index contains feature names, values are importance scores.
        """
        if self.problem_type == 'classification':
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        else:
            model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        
        model.fit(self.df, self.y)
        importances = pd.Series(model.feature_importances_, index=self.df.columns)
        importances = importances.sort_values(ascending=False)
        return importances

    def _get_mutual_info_features(self) -> pd.Series:
        """
        Compute feature importances using Mutual Information.
        
        Automatically uses mutual_info_classif for classification tasks
        or mutual_info_regression for regression tasks. Mutual Information measures
        the amount of information gained about the target variable by knowing the feature.
        Higher values indicate stronger relationships.
        
        Returns:
        --------
        pd.Series
            Mutual information scores sorted in descending order.
            Index contains feature names, values are MI scores.
        """
        if self.problem_type == 'classification':
            mi = mutual_info_classif(self.df, self.y, random_state=42)
        else:
            mi = mutual_info_regression(self.df, self.y, random_state=42)
        
        mi_series = pd.Series(mi, index=self.df.columns)
        mi_series = mi_series.sort_values(ascending=False)
        return mi_series
    
    def _combine_score(self, rf: pd.Series, mi: pd.Series) -> pd.Series:
        """
        Combine Random Forest and Mutual Information scores into a single score.
        
        Normalizes both scores to [0, 1] range and combines them with weighted average:
        - 70% weight for Random Forest importance
        - 30% weight for Mutual Information score
        
        This approach leverages the strengths of both methods: RF captures non-linear
        relationships and feature interactions, while MI captures general dependencies.
        
        Parameters:
        -----------
        rf : pd.Series
            Random Forest feature importances
        mi : pd.Series
            Mutual Information feature scores
        
        Returns:
        --------
        pd.Series
            Combined normalized scores sorted in descending order.
            Higher scores indicate more important features.
        """
        rf_norm = rf / rf.max()
        mi_norm = mi / mi.max()
        combined = 0.7 * rf_norm + 0.3 * mi_norm
        combined = combined.sort_values(ascending=False)
        return combined
    
