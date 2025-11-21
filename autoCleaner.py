"""
Production-ready AutoCleaner
- sklearn-compatible: fit, transform, fit_transform
- robust to schema drift (missing/new columns)
- avoids data leakage (fit only on training data)
- deterministic column ordering (final_columns)
- scalable TF-IDF per-text-column (stores vectorizers)
- numeric outlier clipping (IQR) stored and applied on transform
- drops id-like/constants/near-empty columns (tracked in metadata)
- correlation-based drop restricted to original numeric features
- supports OneHotEncoder for small categories and frequency encoding for large

Usage:
    cleaner = AutoCleaner(min_unique_ratio_for_id=0.9, small_cat_threshold=50)
    X_train_clean = cleaner.fit_transform(X_train_raw)
    X_val_clean   = cleaner.transform(X_val_raw)
    X_test_clean  = cleaner.transform(X_test_raw)

"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer


@dataclass
class AutoCleanerConfig:
    min_unique_ratio_for_id: float = 0.9
    near_empty_threshold: float = 0.95
    high_corr_threshold: float = 0.9
    small_cat_threshold: int = 50
    tfidf_max_features: int = 2000
    tfidf_ngram_range: Tuple[int, int] = (1, 2)


class AutoCleaner:
    """Production-ready data cleaner.

    Key design decisions:
    - Fit only on training data. transform must be idempotent and robust to missing columns.
    - Keep a deterministic `final_columns` list so transformed outputs always align.
    - Avoid running expensive correlation/TF-IDF operations across thousands of columns when possible.
    """

    def __init__(self, config: Optional[AutoCleanerConfig] = None):
        self.config = config or AutoCleanerConfig()
        # metadata stores learned artifacts and schema information
        self.metadata: Dict[str, Any] = {
            "dropped_columns": [],
            "numeric_medians": {},
            "categorical_modes": {},
            "outlier_bounds": {},
            "column_types": {},
            "tfidf_vectorizers": {},
            "categorical_encoders": {},
            "frequency_mappings": {},
            "small_categories": [],
            "big_categories": [],
            "scaled_columns": [],
            "scaler": None,
            "high_corr_columns": [],
            "final_columns": None,
        }
        self._fitted = False

    # --------------------------- Public API ---------------------------
    def fit(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit cleaner on training data and return cleaned training dataframe."""
        df = df.copy()

        # 1. Basic housekeeping
        df = self._remove_duplicates(df)
        self.metadata["column_types"] = self._detect_column_types(df)

        # 2. Drop near-empty/constant/id-like columns first (so they don't pollute stats)
        df = self._drop_empty_columns(df)
        df = self._drop_constants(df)
        df = self._drop_id_columns(df)

        # Recompute types after drops
        self.metadata["column_types"] = self._detect_column_types(df)

        # 3. Learn missing-value strategies
        self._fit_missing_values(df)
        df = self._apply_missing_values(df)

        # 4. Datetime features (deterministic)
        df = self._extract_datetime_features(df)

        # 5. Text features (fit vectorizers; limit vocabulary)
        df = self._fit_and_apply_text_features(df)

        # 6. Fit outlier bounds on numeric columns (IQR) then clip
        self._fit_outlier_bounds(df)
        df = self._apply_outlier_bounds(df)

        # 7. Scale numeric columns
        df = self._fit_scale_numeric(df)

        # 8. Fit categorical encoders
        self._fit_categorical_encoders(df)
        df = self._apply_categorical_encoders(df)

        # 9. Drop highly correlated numeric features (only original numeric features)
        df = self._drop_highly_correlated_columns(df)

        # 10. Record final column order and mark fitted
        self.metadata["final_columns"] = list(df.columns)
        self._fitted = True

        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform data using learned statistics. Works on validation/test/external data."""
        if not self._fitted:
            raise RuntimeError("AutoCleaner must be fitted before calling transform().")

        df = df.copy()
        df = self._remove_duplicates(df)

        # Drop columns that were dropped during fit (ignore if missing)
        df = df.drop(columns=self.metadata.get("dropped_columns", []), errors="ignore")

        # Missing values
        df = self._apply_missing_values(df)

        # Datetime
        df = self._extract_datetime_features(df)

        # Text
        df = self._apply_text_features(df)

        # Outliers
        df = self._apply_outlier_bounds(df)

        # Numeric scaling
        df = self._apply_scale_numeric(df)

        # Categorical encoders
        df = self._apply_categorical_encoders(df)

        # Drop high-correlation columns identified at fit
        df = df.drop(columns=self.metadata.get("high_corr_columns", []), errors="ignore")

        # Reindex to final_columns to ensure consistent shape; missing columns filled with 0
        final_cols = self.metadata.get("final_columns") or []
        df = self._reindex_to_final(df, final_cols)

        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df)

    def get_metadata(self) -> Dict[str, Any]:
        return self.metadata

    # --------------------------- Helpers ---------------------------
    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.drop_duplicates()

    def _detect_column_types(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        types = {"numeric": [], "categorical": [], "text": [], "boolean": [], "datetime": [], "id_like": []}
        n = max(len(df), 1)
        for col in df.columns:
            unique_ratio = df[col].nunique(dropna=True) / n
            if pd.api.types.is_bool_dtype(df[col]):
                types["boolean"].append(col)
            elif pd.api.types.is_numeric_dtype(df[col]):
                types["numeric"].append(col)
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                types["datetime"].append(col)
            else:
                # object-like: decide text vs categorical by average length
                try:
                    avg_len = df[col].dropna().astype(str).str.len().mean()
                    if pd.notna(avg_len) and avg_len > 40:
                        types["text"].append(col)
                    else:
                        types["categorical"].append(col)
                except Exception:
                    types["categorical"].append(col)

            if unique_ratio >= self.config.min_unique_ratio_for_id:
                types["id_like"].append(col)

        return types

    # ---------------- Missing values ----------------
    def _fit_missing_values(self, df: pd.DataFrame) -> None:
        numeric_cols = [c for c in self.metadata["column_types"].get("numeric", []) if c in df.columns]
        cat_cols = [c for c in self.metadata["column_types"].get("categorical", []) if c in df.columns]
        text_cols = [c for c in self.metadata["column_types"].get("text", []) if c in df.columns]

        for col in numeric_cols:
            median_val = df[col].median()
            if pd.isna(median_val):
                median_val = 0.0
            self.metadata["numeric_medians"][col] = float(median_val)

        for col in cat_cols:
            modes = df[col].mode(dropna=True)
            if len(modes) > 0:
                self.metadata["categorical_modes"][col] = modes.iloc[0]
            else:
                self.metadata["categorical_modes"][col] = ""

        # For text columns, we'll fill with empty string at transform time (no learned stat)

    def _apply_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        # Numeric
        for col, med in self.metadata.get("numeric_medians", {}).items():
            if col in df.columns:
                df[col] = df[col].fillna(med)
        # Categorical
        for col, mode in self.metadata.get("categorical_modes", {}).items():
            if col in df.columns:
                df[col] = df[col].fillna(mode)
        # Text
        for col in self.metadata["column_types"].get("text", []):
            if col in df.columns:
                df[col] = df[col].astype(str).fillna("")
        # Boolean: convert to int and fillna with 0
        for col in self.metadata["column_types"].get("boolean", []):
            if col in df.columns:
                df[col] = df[col].astype(float).fillna(0).astype(int)

        return df

    # ---------------- Datetime ----------------
    def _extract_datetime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        date_cols = [c for c in self.metadata["column_types"].get("datetime", []) if c in df.columns]
        for col in date_cols:
            dt = pd.to_datetime(df[col], errors="coerce")
            df[f"{col}_year"] = dt.dt.year.astype(float)
            df[f"{col}_month"] = dt.dt.month.astype(float)
            df[f"{col}_day"] = dt.dt.day.astype(float)
            df[f"{col}_hour"] = dt.dt.hour.astype(float)
            df[f"{col}_minute"] = dt.dt.minute.astype(float)
            df[f"{col}_second"] = dt.dt.second.astype(float)
            df[f"{col}_dayofweek"] = dt.dt.dayofweek.astype(float)
            df[f"{col}_dayofyear"] = dt.dt.dayofyear.astype(float)
            # week may produce YearWeek objects; convert safely
            try:
                df[f"{col}_week"] = dt.dt.isocalendar().week.astype(float)
            except Exception:
                df[f"{col}_week"] = np.nan
        return df

    # ---------------- Text features ----------------
    def _fit_and_apply_text_features(self, df: pd.DataFrame) -> pd.DataFrame:
        text_cols = [c for c in self.metadata["column_types"].get("text", []) if c in df.columns]
        for col in text_cols:
            # prepare column
            df[col] = df[col].astype(str).fillna("")
            vec = TfidfVectorizer(max_features=self.config.tfidf_max_features, ngram_range=self.config.tfidf_ngram_range, stop_words="english")
            matrix = vec.fit_transform(df[col])
            feature_names = vec.get_feature_names_out()
            tfidf_df = pd.DataFrame(matrix.toarray(), columns=[f"{col}__tfidf__{f}" for f in feature_names], index=df.index)
            df = df.drop(columns=[col], errors="ignore")
            df = pd.concat([df, tfidf_df], axis=1)
            self.metadata["tfidf_vectorizers"][col] = vec
        return df

    def _apply_text_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.metadata.get("tfidf_vectorizers"):
            return df
        for col, vec in self.metadata["tfidf_vectorizers"].items():
            if col in df.columns:
                df[col] = df[col].astype(str).fillna("")
                matrix = vec.transform(df[col])
                feature_names = vec.get_feature_names_out()
                tfidf_df = pd.DataFrame(matrix.toarray(), columns=[f"{col}__tfidf__{f}" for f in feature_names], index=df.index)
                df = df.drop(columns=[col], errors="ignore")
                df = pd.concat([df, tfidf_df], axis=1)
            else:
                # Column missing in this dataset -> create zero-columns matching fitted vectorizer
                feature_names = vec.get_feature_names_out()
                zero_df = pd.DataFrame(0, index=df.index, columns=[f"{col}__tfidf__{f}" for f in feature_names])
                df = pd.concat([df, zero_df], axis=1)
        return df

    # ---------------- Outliers ----------------
    def _fit_outlier_bounds(self, df: pd.DataFrame) -> None:
        numeric_cols = [c for c in self.metadata["column_types"].get("numeric", []) if c in df.columns]
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            # If bounds are NaN, fallback to min/max observed
            if pd.isna(lower) or pd.isna(upper):
                lower = float(df[col].min()) if pd.api.types.is_numeric_dtype(df[col]) else np.nan
                upper = float(df[col].max()) if pd.api.types.is_numeric_dtype(df[col]) else np.nan
            self.metadata["outlier_bounds"][col] = (float(lower), float(upper))

    def _apply_outlier_bounds(self, df: pd.DataFrame) -> pd.DataFrame:
        for col, (lower, upper) in self.metadata.get("outlier_bounds", {}).items():
            if col in df.columns:
                try:
                    df[col] = df[col].clip(lower=lower, upper=upper)
                except Exception:
                    pass
        return df

    # ---------------- Scale numeric ----------------
    def _fit_scale_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = [c for c in self.metadata["column_types"].get("numeric", []) if c in df.columns]
        if not numeric_cols:
            self.metadata["scaler"] = None
            self.metadata["scaled_columns"] = []
            return df
        scaler = StandardScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols].astype(float))
        self.metadata["scaler"] = scaler
        self.metadata["scaled_columns"] = numeric_cols
        return df

    def _apply_scale_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        scaler = self.metadata.get("scaler")
        expected_cols = self.metadata.get("scaled_columns", [])
        if not scaler or not expected_cols:
            return df
        # build temp frame with expected cols; missing filled with 0
        temp = pd.DataFrame(index=df.index)
        for c in expected_cols:
            if c in df.columns:
                temp[c] = df[c].astype(float).fillna(0)
            else:
                temp[c] = 0.0
        transformed = scaler.transform(temp[expected_cols])
        # write back only columns that exist in df
        for i, c in enumerate(expected_cols):
            if c in df.columns:
                df[c] = transformed[:, i]
        return df

    # ---------------- Categorical encoders ----------------
    def _fit_categorical_encoders(self, df: pd.DataFrame) -> None:
        cat_cols = [c for c in self.metadata["column_types"].get("categorical", []) if c in df.columns]
        small_cats = [c for c in cat_cols if df[c].nunique(dropna=True) <= self.config.small_cat_threshold]
        big_cats = [c for c in cat_cols if c not in small_cats]

        # Fit OneHotEncoder for small categories
        if small_cats:
            ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            ohe.fit(df[small_cats])
            self.metadata["categorical_encoders"]["onehot"] = ohe
            self.metadata["small_categories"] = small_cats

        # Frequency mappings for big categories
        freq_maps = {}
        for c in big_cats:
            freq_maps[c] = (df[c].fillna("__NA__").value_counts(normalize=True).to_dict())
        self.metadata["frequency_mappings"] = freq_maps
        self.metadata["big_categories"] = big_cats

    def _apply_categorical_encoders(self, df: pd.DataFrame) -> pd.DataFrame:
        # Boolean done first
        for col in self.metadata["column_types"].get("boolean", []):
            if col in df.columns:
                try:
                    df[col] = df[col].astype(float).fillna(0).astype(int)
                except Exception:
                    df[col] = df[col].fillna(0)
        # Onehot
        if "onehot" in self.metadata.get("categorical_encoders", {}):
            small_cats = self.metadata.get("small_categories", [])
            available = [c for c in small_cats if c in df.columns]
            if available:
                ohe = self.metadata["categorical_encoders"]["onehot"]
                # ensure ordering
                ordered = [c for c in small_cats if c in available]
                try:
                    arr = ohe.transform(df[ordered])
                    cols = ohe.get_feature_names_out(ordered)
                    ohe_df = pd.DataFrame(arr, index=df.index, columns=cols)
                    df = df.drop(columns=ordered, errors="ignore")
                    df = pd.concat([df, ohe_df], axis=1)
                except Exception:
                    # fallback: keep original columns
                    pass
        # Frequency enc
        for c, fmap in self.metadata.get("frequency_mappings", {}).items():
            if c in df.columns:
                df[c] = df[c].map(fmap).fillna(0.0)
        return df

    # ---------------- Drops ----------------
    def _drop_constants(self, df: pd.DataFrame) -> pd.DataFrame:
        constants = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
        if constants:
            self.metadata["dropped_columns"].extend(constants)
            df = df.drop(columns=constants, errors="ignore")
        return df

    def _drop_id_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        id_like = []
        for c in list(df.columns):
            uniq = df[c].nunique(dropna=True) / max(len(df), 1)
            if uniq >= self.config.min_unique_ratio_for_id:
                id_like.append(c)
        if id_like:
            self.metadata["dropped_columns"].extend(id_like)
            df = df.drop(columns=id_like, errors="ignore")
        return df

    def _drop_empty_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        missing_ratio = df.isnull().mean()
        near_empty = missing_ratio[missing_ratio >= self.config.near_empty_threshold].index.tolist()
        if near_empty:
            self.metadata["dropped_columns"].extend(near_empty)
            df = df.drop(columns=near_empty, errors="ignore")
        return df

    def _drop_highly_correlated_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        # Only consider numeric columns that were originally numeric (avoid TF-IDF explosion)
        numeric_cols = [c for c in self.metadata["column_types"].get("numeric", []) if c in df.columns]
        if len(numeric_cols) < 2:
            self.metadata["high_corr_columns"] = []
            return df
        corr = df[numeric_cols].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if any(upper[col] > self.config.high_corr_threshold)]
        if to_drop:
            self.metadata["dropped_columns"].extend(to_drop)
            df = df.drop(columns=to_drop, errors="ignore")
        self.metadata["high_corr_columns"] = to_drop
        return df

    # ---------------- Utility ----------------
    def _reindex_to_final(self, df: pd.DataFrame, final_cols: List[str]) -> pd.DataFrame:
        # If column missing -> create with zeros
        missing = [c for c in final_cols if c not in df.columns]
        if missing:
            fill = pd.DataFrame(0, index=df.index, columns=missing)
            df = pd.concat([df, fill], axis=1)
        # Only keep final columns and in order
        return df.reindex(columns=final_cols, fill_value=0)



