# AutoML Project - Technical Documentation

## Table of Contents

1. [Project Overview](#project-overview)
2. [Technology Stack](#technology-stack)
   - [Core Dependencies](#core-dependencies)
   - [Key Libraries](#key-libraries)
   - [Supporting Dependencies](#supporting-dependencies)
3. [Project Structure](#project-structure)
4. [Virtual Environment Setup](#virtual-environment-setup)
5. [Installation Instructions](#installation-instructions)
6. [Package Versions and Compatibility](#package-versions-and-compatibility)
7. [Core Modules](#core-modules)
   - [Main Pipeline](#main-pipeline-mainpy)
   - [Data Loader](#data-loader-dataloaderpy)
   - [Feature Selection](#feature-selection-feathureselectionpy)
   - [Model](#model-modelpy)
   - [Model Configuration](#model-configuration-modelconfigpy)
   - [Ensemble Builder](#ensemble-builder-ensemblebuilderpy)
   - [Evaluator](#evaluator-evaluatorpy)
   - [AutoCleaner](#autocleaner-autocleanerpy)
     - [Features](#features)
     - [Usage Example](#usage-example)
     - [Key Methods](#key-methods)
     - [Design Pattern](#design-pattern)
     - [Metadata Structure](#metadata-structure)
8. [Use Cases](#use-cases)
9. [Development Guidelines](#development-guidelines)
10. [Performance Considerations](#performance-considerations)
11. [Troubleshooting](#troubleshooting)
12. [Future Enhancements](#future-enhancements)
13. [License and Credits](#license-and-credits)
14. [Contact and Support](#contact-and-support)

## Project Overview

This project is an AutoML (Automated Machine Learning) system designed to automate the machine learning pipeline, including data preprocessing, model selection, training, and evaluation. The project uses Python 3.12 and leverages popular data science and machine learning libraries.

## Technology Stack

### Core Dependencies

- **Python**: 3.12.7
- **Virtual Environment**: autoMl (venv)

### Key Libraries

1. **pandas (2.3.3)**
   - Purpose: Data manipulation and analysis
   - Use Cases: Data loading, cleaning, transformation, and feature engineering
   - Key Features: DataFrame operations, data I/O, time series handling

2. **numpy (2.3.4)**
   - Purpose: Numerical computing foundation
   - Use Cases: Array operations, mathematical computations, linear algebra
   - Key Features: Multi-dimensional arrays, broadcasting, vectorized operations

3. **scikit-learn (1.7.2)**
   - Purpose: Machine learning algorithms and utilities
   - Use Cases: Model training, evaluation, preprocessing, feature selection
   - Key Features: Classification, regression, clustering, model selection, cross-validation

4. **xgboost (3.1.1)**
   - Purpose: Gradient boosting framework with regularization
   - Use Cases: High-performance classification and regression
   - Key Features: Tree-based ensemble learning, regularization, parallel processing

5. **lightgbm (4.6.0)**
   - Purpose: Fast gradient boosting framework
   - Use Cases: Large-scale machine learning with categorical features
   - Key Features: Leaf-wise tree growth, efficient memory usage, fast training

6. **catboost (1.2.8)**
   - Purpose: Gradient boosting with automatic categorical feature handling
   - Use Cases: Classification and regression with mixed data types
   - Key Features: Built-in categorical encoding, robust to overfitting, GPU support

7. **matplotlib (3.10.7)**
   - Purpose: Data visualization and plotting
   - Use Cases: Model performance visualization, data exploration plots
   - Key Features: Publication-quality plots, multiple backends, extensive customization

8. **plotly (6.5.0)**
   - Purpose: Interactive data visualization
   - Use Cases: Interactive model analysis, web-based dashboards
   - Key Features: Interactive plots, 3D visualization, web integration

9. **joblib (1.5.2)**
   - Purpose: Parallel processing and model persistence
   - Use Cases: Model serialization, parallel computation, caching
   - Key Features: Efficient model saving/loading, multiprocessing support

10. **kaggle (1.7.4.5)**
    - Purpose: Kaggle API client for dataset and competition management
    - Use Cases: Downloading datasets, submitting competition results, accessing Kaggle resources
    - Key Features: Dataset download, competition submission, API authentication

11. **black (24.8.0)**
    - Purpose: Python code formatter
    - Use Cases: Consistent code formatting, automated style enforcement
    - Key Features: PEP 8 compliance, fast formatting, minimal configuration

### Supporting Dependencies

- **scipy (1.16.3)**: Scientific computing and statistical functions
- **python-dateutil (2.9.0.post0)**: Date and time utilities
- **pytz (2025.2)**: Timezone definitions
- **tzdata (2025.2)**: Timezone database
- **threadpoolctl (3.6.0)**: Thread pool control for parallel processing
- **six (1.17.0)**: Python 2 and 3 compatibility utilities
- **requests (2.32.5)**: HTTP library for API requests
- **tqdm (4.67.1)**: Progress bars for long-running operations
- **certifi (2025.11.12)**: SSL certificate bundle
- **urllib3 (2.5.0)**: HTTP client library
- **protobuf (6.33.1)**: Protocol buffer support
- **bleach (6.3.0)**: HTML sanitization
- **python-slugify (8.0.4)**: String slugification utilities
- **text-unidecode (1.3)**: Text transliteration
- **charset-normalizer (3.4.4)**: Character encoding detection
- **idna (3.11)**: Internationalized Domain Names support
- **webencodings (0.5.1)**: Web encoding utilities
- **graphviz (0.21)**: Graph visualization library
- **contourpy (1.3.3)**: Contour plotting for matplotlib
- **cycler (0.12.1)**: Style cycling for matplotlib
- **fonttools (4.60.1)**: Font manipulation utilities
- **kiwisolver (1.4.9)**: Constraint solver for layout
- **packaging (25.0)**: Core utilities for Python packages
- **pillow (12.0.0)**: Image processing library
- **pyparsing (3.2.5)**: Parsing library
- **narwhals (2.12.0)**: DataFrame interoperability layer

## Project Structure

```
automl/
├── autoMl/              # Virtual environment directory
│   ├── bin/            # Executable files and activation scripts
│   ├── include/        # Header files
│   ├── lib/            # Python packages and dependencies
│   └── pyvenv.cfg      # Virtual environment configuration
├── main.py                 # Main entry point for AutoML pipeline
├── data_loader.py          # Data loading utilities
├── autoCleaner.py          # Automatic data cleaning class
├── feathureSelection.py    # Feature selection module
├── problem_detector.py     # Problem type detection
├── model.py                # Model training and hyperparameter tuning
├── model_config.py         # Model configurations and hyperparameter spaces
├── ensemble_builder.py     # Ensemble model building
├── evaluator.py            # Model evaluation and selection
├── trainer.py              # Training utilities
├── util.py                 # Utility functions
├── requirements.txt        # Python package dependencies
├── README.md               # Project README
└── TECHNICAL_DOCUMENTATION.md  # This file
```

## Virtual Environment Setup

### Activation

**macOS/Linux:**
```bash
source autoMl/bin/activate
```

**Windows:**
```bash
autoMl\Scripts\activate
```

### Deactivation
```bash
deactivate
```

## Installation Instructions

### Prerequisites
- Python 3.12 or higher
- pip (Python package installer)

### Setup Steps

1. **Navigate to project directory:**
   ```bash
   cd /Users/sachinvikas/Desktop/aiproject/automl
   ```

2. **Activate virtual environment:**
   ```bash
   source autoMl/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   Or install packages individually:
   ```bash
   pip install pandas numpy scikit-learn joblib kaggle
   ```

4. **Setup Kaggle API (Optional):**
   - Create a Kaggle account at https://www.kaggle.com
   - Go to Account → API → Create New API Token
   - Download the `kaggle.json` file
   - Place it in `~/.kaggle/kaggle.json` (or set `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables)

## Package Versions and Compatibility

All packages are pinned to specific versions in `requirements.txt` to ensure reproducibility:

- **pandas 2.3.3**: Latest stable version with improved performance
- **numpy 2.3.4**: Latest version with enhanced array operations
- **scikit-learn 1.7.2**: Latest stable ML library version
- **joblib 1.5.2**: Latest version for efficient parallel processing
- **kaggle 1.7.4.5**: Latest version for Kaggle API integration

## Core Modules

### Main Pipeline (`main.py`)

The main entry point for the AutoML pipeline that orchestrates the complete workflow.

#### Overview

The `main.py` script implements a comprehensive AutoML pipeline that automates:
1. Data loading and splitting
2. Data cleaning and preprocessing
3. Feature selection
4. Model training and hyperparameter tuning
5. Ensemble building
6. Model evaluation and selection
7. Prediction generation

#### Workflow Steps

1. **Data Loading**: Loads training and test datasets using `data_loader.py`
2. **Data Splitting**: Splits data into train (64%), validation (16%), and test (20%) sets
3. **Data Cleaning**: Applies `AutoCleaner` to clean and preprocess features
4. **Feature Selection**: Uses `FeatureSelection` to select top N features
5. **Model Training**: Trains multiple models and performs hyperparameter tuning
6. **Ensemble Building**: Creates voting and stacking ensembles
7. **Model Selection**: Evaluates and selects the best model
8. **Prediction**: Generates predictions on test data

#### Configuration

- `RANDOM_STATE = 42`: Random seed for reproducibility
- `TEST_SIZE = 0.2`: Test set size (20%)
- `TOP_N_FEATURES = 20`: Number of top features to select
- `MIN_SCORE_THRESHOLD = 0.01`: Minimum improvement for ensemble selection

#### Usage

```bash
python main.py
```

### Data Loader (`data_loader.py`)

Simple utilities for loading training and test datasets from CSV files.

#### Functions

- `load_data_train(file_path)`: Load training dataset from CSV
- `load_data_test(file_path)`: Load test dataset from CSV

#### Usage Example

```python
from data_loader import load_data_train, load_data_test

train_data = load_data_train("train.csv")
test_data = load_data_test("test.csv")
```

### Feature Selection (`feathureSelection.py`)

Automatic feature selection class that combines multiple feature selection techniques.

#### Overview

The `FeatureSelection` class performs comprehensive feature selection using:
1. Variance threshold filtering (removes low variance features)
2. Correlation-based filtering (removes highly correlated features)
3. Random Forest importance scoring
4. Mutual Information scoring
5. Combined weighted scoring (70% RF + 30% MI)

#### Key Features

- **Automatic Problem Detection**: Detects classification vs regression automatically
- **Multi-Method Scoring**: Combines Random Forest and Mutual Information
- **Progressive Filtering**: Removes low variance and highly correlated features first
- **Weighted Combination**: Normalizes and combines scores for final ranking

#### Usage Example

```python
from feathureSelection import FeatureSelection

selector = FeatureSelection(X_train_cleaned, y_train)
feature_scores = selector.selection()
top_features = feature_scores.head(20).index.tolist()
```

#### Key Methods

- `selection()`: Main method that executes the complete feature selection pipeline
- `_remove_low_variance_features()`: Removes features with variance < threshold
- `_remove_highly_correlated_features()`: Removes features with correlation > threshold
- `_select_features_by_importance()`: Computes Random Forest feature importances
- `_get_mutual_info_features()`: Computes Mutual Information scores
- `_combine_score()`: Combines RF and MI scores with weighted average

### Model (`model.py`)

Automated model selection and hyperparameter tuning class.

#### Overview

The `Model` class provides end-to-end model selection and optimization:
1. Baseline model evaluation (Logistic Regression)
2. Multi-model training with default hyperparameters
3. Top model selection for hyperparameter tuning
4. Randomized/Grid search for hyperparameter optimization
5. Best model selection based on cross-validation scores

#### Supported Models

- Logistic Regression
- Random Forest
- Gradient Boosting
- SVC (Support Vector Classifier)
- KNN (K-Nearest Neighbors)
- XGBoost
- LightGBM
- CatBoost

#### Key Methods

- `baseline()`: Evaluate baseline model performance
- `apply_model()`: Main workflow method for model selection and tuning
- `model_training()`: Train all models with default hyperparameters
- `select_models_to_tune()`: Select top N models for hyperparameter tuning
- `tune_models()`: Perform randomized search hyperparameter tuning
- `tune_best_model()`: Perform exhaustive grid search on best model
- `select_best_model()`: Select best model from tuning results

#### Usage Example

```python
from model import Model

model = Model(X_train, y_train, X_test, y_test)
baseline_score = model.baseline()
best_models = model.apply_model()
```

### Model Configuration (`model_config.py`)

Centralized configuration for model definitions and hyperparameter search spaces.

#### Functions

- `get_models()`: Returns dictionary of initialized models for baseline evaluation
- `get_param_spaces()`: Returns hyperparameter search spaces for randomized search
- `get_param_spacesGrid()`: Returns hyperparameter search spaces for grid search

#### Configuration

- `SEARCH_TYPE`: Dictionary mapping model names to search strategy ("random" or "grid")

#### Models and Hyperparameters

Each model configuration includes:
- Model instance initialization
- Hyperparameter search space definition
- Search strategy (randomized vs grid search)

### Ensemble Builder (`ensemble_builder.py`)

Build and evaluate ensemble models from base models.

#### Overview

The `EnsembleBuilder` class creates ensemble models by:
1. Filtering models by performance score
2. Removing highly correlated models
3. Building voting and stacking classifiers
4. Evaluating and comparing ensembles

#### Key Features

- **Intelligent Model Selection**: Filters models by score margin and top N
- **Correlation-Based Pruning**: Removes redundant models to improve diversity
- **Automatic Voting Type**: Selects hard or soft voting based on model capabilities
- **Flexible Meta-Learner**: Uses XGBoost or LogisticRegression for stacking

#### Key Methods

- `create_and_evaluate()`: Main method that orchestrates ensemble building
- `_filter_by_score()`: Filter models by score margin and top N
- `_drop_correlated()`: Remove highly correlated models
- `build_voting_classifier()`: Build voting classifier (hard/soft)
- `build_stacking_classifier()`: Build stacking classifier with meta-learner

#### Usage Example

```python
from ensemble_builder import EnsembleBuilder

ensemble_builder = EnsembleBuilder(best_models, top_n=3, score_margin=0.05)
ensemble_results = ensemble_builder.create_and_evaluate(X_train, y_train, X_val, y_val)
best_ensemble = ensemble_results['best']['model']
```

### Evaluator (`evaluator.py`)

Model evaluator and selector for comparing base and ensemble models.

#### Overview

The `Evaluator` class maintains a leaderboard of model performance and provides intelligent selection logic to choose the best model between base models and ensemble models.

#### Key Features

- **Comprehensive Evaluation**: Tracks accuracy and AUC metrics
- **Leaderboard Management**: Maintains sorted list of model results
- **Intelligent Selection**: Chooses between base and ensemble models based on improvement threshold
- **AUC Consideration**: Uses AUC as secondary metric when accuracy is close

#### Key Methods

- `add_result()`: Add model evaluation result to leaderboard
- `choose_final_model()`: Select best model between base and ensemble
- `get_leaderboard()`: Get sorted leaderboard by accuracy

#### Selection Logic

The `choose_final_model()` method implements:
1. Rule 1: Ensemble must outperform base by at least `min_score` threshold
2. Rule 2: If accuracy is close, consider AUC improvement (>0.03)
3. Default: Select base model if ensemble doesn't meet criteria

#### Usage Example

```python
from evaluator import Evaluator

evaluator = Evaluator(X_train, y_train, X_test, y_test, min_score=0.01)
evaluator.add_result('XGBoost', xgb_model, X_val, y_val)
evaluator.add_result('Voting Ensemble', voting_model, X_val, y_val)
leaderboard = evaluator.get_leaderboard()
best_model = evaluator.choose_final_model(base_result, ensemble_result)
```

### AutoCleaner (`autoCleaner.py`)

The `AutoCleaner` class provides automated data cleaning capabilities following the scikit-learn fit/transform pattern.

#### Features

1. **Automatic Column Type Detection**
   - Categorizes columns as: numeric, categorical, text, boolean, datetime, or ID-like
   - Uses heuristics like uniqueness ratio and average string length for classification

2. **Missing Value Handling**
   - Learns median values for numeric columns during `fit()`
   - Learns mode values for categorical columns during `fit()`
   - Fills text columns with empty strings
   - Applies learned statistics during `transform()` for consistent imputation

3. **Duplicate Removal**
   - Automatically removes duplicate rows from datasets

4. **Outlier Detection and Handling**
   - Uses Interquartile Range (IQR) method to detect outliers in numeric columns
   - Calculates lower and upper bounds: Q1 - 1.5*IQR and Q3 + 1.5*IQR
   - Clips outlier values to bounds during `transform()` to prevent extreme values from affecting models

5. **Constant Column Removal**
   - Automatically identifies and removes columns with only one unique value
   - These columns provide no information for machine learning models

6. **ID Column Removal**
   - Automatically identifies and removes ID-like columns (uniqueness ratio >90%)
   - These columns are typically identifiers and not useful for machine learning

7. **Empty Column Removal**
   - Automatically identifies and removes columns with >95% missing values
   - These columns contain insufficient information for modeling

8. **Highly Correlated Column Removal**
   - Identifies and removes numeric columns with correlation >0.9
   - Prevents multicollinearity issues in machine learning models
   - Removes redundant features to improve model performance

9. **Datetime Feature Extraction**
   - Automatically extracts features from datetime columns
   - Creates: year, month, day, hour, minute, second, dayofweek, dayofyear, week
   - Enables time-based feature engineering without manual coding

10. **Text Feature Extraction (TF-IDF)**
    - Applies TF-IDF vectorization to text columns
    - Extracts up to 2000 features with 1-2 gram ranges
    - Removes English stop words automatically
    - Learns vocabulary from training data and applies to test data

11. **Numeric Scaling**
    - Applies StandardScaler to normalize numeric features
    - Learns mean and standard deviation from training data
    - Ensures consistent scaling across train/test splits

12. **Categorical Encoding**
    - **One-Hot Encoding**: For categorical columns with <50 unique values
      - Fits OneHotEncoder on training data
      - Handles unknown categories gracefully
    - **Frequency Encoding**: For categorical columns with >=50 unique values
      - Stores frequency mappings from training data
      - Prevents data leakage by using training statistics only

13. **Metadata Storage**
    - Maintains comprehensive metadata dictionary with all learned statistics
    - Stores: column types, imputation values, outlier bounds, encoders, scalers, and dropped columns
    - Enables consistent transformations across train/test splits
    - Prevents data leakage through proper fit/transform pattern

#### Usage Example

```python
from autoCleaner import AutoCleaner
import pandas as pd

# Initialize cleaner
cleaner = AutoCleaner()

# Fit on training data
train_data = pd.read_csv("train.csv")
cleaner.fit(train_data)

# Transform test data using learned statistics
test_data = pd.read_csv("test.csv")
cleaned_test = cleaner.transform(test_data)

# Access metadata
metadata = cleaner.get_metadata()
print(metadata['column_types'])
print(metadata['numeric_medians'])
print(metadata['outlier_columns'])
print(metadata['dropped_columns'])
```

#### Key Methods

**Public Methods:**
- `fit(df)`: Learn statistics from training data and return cleaned dataframe
  - **Processing Order:**
    1. Remove duplicates
    2. Detect and categorize column types
    3. Learn missing value imputation statistics (medians, modes)
    4. Drop ID-like columns (uniqueness >90%)
    5. Drop constant columns (single unique value)
    6. Drop empty columns (>95% missing)
    7. Extract datetime features (year, month, day, etc.)
    8. Extract text features using TF-IDF
    9. Learn outlier bounds using IQR method
    10. Drop highly correlated columns (correlation >0.9)
    11. Scale numeric columns using StandardScaler
    12. Fit categorical encoders (OneHotEncoder for small categories, frequency mappings for large)
    13. Apply categorical encoders to training data
  - Returns cleaned training dataframe

- `transform(df)`: Apply learned transformations to new data
  - **Processing Order:**
    1. Remove duplicates
    2. Drop columns that were removed during fit
    3. Fill missing values using learned statistics
    4. Clip outliers to learned bounds
    5. Extract datetime features (same as fit)
    6. Apply TF-IDF using fitted vectorizers
    7. Drop highly correlated columns (same as fit)
    8. Scale numeric columns using fitted StandardScaler
    9. Apply categorical encoders using fitted encoders/mappings
  - Returns transformed dataframe ready for machine learning

- `get_metadata()`: Retrieve learned statistics and metadata dictionary

**Internal Methods - Column Detection & Type Management:**
- `_detect_column_types(df)`: Categorize columns by type (numeric, categorical, text, boolean, datetime, id_like)
- `_remove_duplicates(df)`: Remove duplicate rows from dataframe

**Internal Methods - Missing Value Handling:**
- `_fit_missing_values(df)`: Learn median values for numeric columns and mode values for categorical columns
- `_apply_missing_values(df)`: Fill missing values using learned statistics (median for numeric, mode for categorical, empty string for text)

**Internal Methods - Outlier Handling:**
- `_fit_outliers_bonds(df)`: Learn outlier bounds using IQR method for numeric columns
- `_apply_outlier_bounds(df)`: Clip outlier values to learned bounds

**Internal Methods - Column Removal:**
- `_drop_id_columns(df)`: Identify and drop ID-like columns (uniqueness ratio >90%)
- `_drop_constants(df)`: Identify and drop columns with only one unique value
- `_drop_empty_columns(df)`: Identify and drop columns with >95% missing values
- `_drop_highly_correlated_columns(df)`: Identify and drop numeric columns with correlation >0.9

**Internal Methods - Feature Engineering:**
- `_date_time_features(df)`: Extract datetime features (year, month, day, hour, etc.) from datetime columns
- `_apply_date_time_features(df)`: Apply datetime feature extraction to new data
- `_text_features(df)`: Extract TF-IDF features from text columns (fits vectorizers)
- `_apply_text_features(df)`: Apply TF-IDF feature extraction using fitted vectorizers

**Internal Methods - Scaling:**
- `_scale_numeric(df)`: Fit StandardScaler and scale numeric columns
- `_apply_scale_numeric(df)`: Apply fitted StandardScaler to new data

**Internal Methods - Categorical Encoding:**
- `_fit_categorical_encoders(df)`: Fit OneHotEncoder for small categories and store frequency mappings for large categories
- `_apply_categorical_encoders(df)`: Apply fitted categorical encoders to new data
- `encode_boolean(df)`: Convert boolean columns to 0/1 integers
- `encode_onehot(df, columns)`: One-hot encode specified columns (used internally)
- `encode_frequency(df, columns)`: Frequency encode specified columns (used internally)
- `encode_categorical(df)`: Legacy method - use `_apply_categorical_encoders()` instead

#### Design Pattern

The AutoCleaner follows the scikit-learn transformer pattern with strict fit/transform symmetry:

- **Fit Phase**: Learn all statistics and transformations from training data
  1. Column type detection and categorization
  2. Missing value imputation statistics (medians, modes)
  3. Outlier bounds using IQR method
  4. Identification of columns to drop (ID-like, constants, empty, highly correlated)
  5. TF-IDF vectorizer fitting for text columns
  6. StandardScaler fitting for numeric columns
  7. Categorical encoder fitting (OneHotEncoder for small categories, frequency mappings for large)
  8. Apply all transformations to training data

- **Transform Phase**: Apply learned transformations to new data consistently
  1. Apply same column drops as in fit
  2. Fill missing values using learned statistics
  3. Clip outliers to learned bounds
  4. Extract datetime features (same extraction as fit)
  5. Apply TF-IDF using fitted vectorizers
  6. Drop highly correlated columns (same as fit)
  7. Scale numeric columns using fitted StandardScaler
  8. Apply categorical encoders using fitted encoders/mappings

**Key Principle**: All transformations learned during `fit()` are applied during `transform()` using the same parameters. This ensures:
- No data leakage (test data statistics never influence training)
- Consistent feature engineering across train/test splits
- Reproducible transformations
- Proper scikit-learn compatibility

#### Metadata Structure

The `metadata` dictionary contains comprehensive information about all learned transformations:

**Column Information:**
- `column_types`: Dictionary categorizing columns by type
  - Keys: 'numeric', 'categorical', 'text', 'boolean', 'datetime', 'id_like'
  - Values: Lists of column names in each category

**Missing Value Handling:**
- `numeric_medians`: Dictionary mapping numeric column names to their median values
- `categorical_modes`: Dictionary mapping categorical column names to their mode values

**Outlier Handling:**
- `outlier_columns`: Dictionary mapping numeric column names to (lower_bound, upper_bound) tuples

**Column Removal:**
- `dropped_columns`: List of all column names that were dropped (ID-like, constants, empty, highly correlated)
- `near_empty_columns`: List of columns with >95% missing values
- `high_corr_columns`: List of highly correlated columns (correlation >0.9)

**Feature Engineering:**
- `tfidf_vectorizers`: Dictionary mapping text column names to fitted TfidfVectorizer objects
- `scaled_columns`: List of numeric columns that were scaled
- `scaler`: Fitted StandardScaler object for numeric columns

**Categorical Encoding:**
- `categorical_encoders`: Dictionary containing fitted encoders
  - `onehot`: Fitted OneHotEncoder for small categories
- `small_categories`: List of categorical columns with <50 unique values (OneHot encoded)
- `big_categories`: List of categorical columns with >=50 unique values (frequency encoded)
- `frequency_mappings`: Dictionary mapping large category column names to frequency mappings (value -> frequency)

## Use Cases

### Data Processing
- Load and manipulate datasets using pandas
- Perform comprehensive automated data cleaning with AutoCleaner
- Handle missing values with learned statistics (median for numeric, mode for categorical)
- Remove duplicates and detect column types automatically
- Detect and handle outliers using IQR method
- Remove constant columns, ID-like columns, empty columns, and highly correlated columns automatically
- Extract datetime features automatically (year, month, day, hour, etc.)
- Extract text features using TF-IDF vectorization
- Scale numeric features using StandardScaler
- Encode categorical features (OneHot for small categories, frequency for large)
- Feature engineering and transformation
- Download datasets from Kaggle using the Kaggle API

### Machine Learning
- Train classification and regression models
- Perform model evaluation and validation
- Hyperparameter tuning and model selection
- Cross-validation and model comparison

### Model Persistence
- Save trained models using joblib
- Load pre-trained models for inference
- Efficient serialization of scikit-learn models

### Kaggle Integration
- Download competition datasets and kernels
- Submit competition predictions
- Access Kaggle datasets programmatically
- Manage Kaggle API credentials

## Development Guidelines

### Code Style
- Follow PEP 8 Python style guide
- Use meaningful variable and function names
- Add docstrings to functions and classes

### Best Practices
1. Always activate the virtual environment before working
2. Keep `requirements.txt` updated when adding new dependencies
3. Use version control (git) to track changes
4. Test code with sample datasets before production use
5. Document complex algorithms and data transformations

## Performance Considerations

- **numpy**: Use vectorized operations instead of loops for better performance
- **pandas**: Leverage built-in methods for data operations
- **joblib**: Utilize parallel processing for computationally intensive tasks
- **scikit-learn**: Use appropriate algorithms based on dataset size and complexity

## Troubleshooting

### Common Issues

1. **Import Errors**
   - Ensure virtual environment is activated
   - Verify all packages are installed: `pip list`
   - Reinstall packages if needed: `pip install -r requirements.txt --force-reinstall`

2. **Version Conflicts**
   - Check Python version compatibility: `python --version`
   - Update packages if needed: `pip install --upgrade package_name`

3. **Memory Issues**
   - Use chunking for large datasets in pandas
   - Consider using sparse matrices for large sparse datasets
   - Optimize data types (e.g., use int32 instead of int64 if appropriate)

## Future Enhancements

Potential additions to the project:
- Enhanced AutoCleaner features:
  - Data type optimization (e.g., downcast numeric types to reduce memory)
  - Additional categorical encoding options (label encoding, target encoding, embedding)
  - Advanced outlier detection methods (Z-score, isolation forest, DBSCAN)
  - Alternative scaling methods (MinMaxScaler, RobustScaler, QuantileTransformer)
  - Feature selection algorithms (mutual information, chi-square, recursive feature elimination)
  - Automated feature interaction creation
  - Polynomial feature generation
  - Binning/discretization for numeric features
- Deep learning frameworks (TensorFlow, PyTorch)
- Data visualization libraries (matplotlib, seaborn)
- Automated feature engineering tools
- Model interpretability libraries (SHAP, LIME)
- Hyperparameter optimization libraries (Optuna, Hyperopt)
- Data validation libraries (Great Expectations)
- Pipeline persistence (save/load fitted cleaners)

## License and Credits

This project uses open-source libraries:
- pandas: BSD License
- numpy: BSD License
- scikit-learn: BSD License
- joblib: BSD License
- kaggle: Apache License 2.0

## Contact and Support

For issues, questions, or contributions, please refer to the project repository or contact the development team.

---

**Last Updated**: January 2025
**Python Version**: 3.12.7
**Project Status**: Active Development

