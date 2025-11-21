# AutoML Pipeline

A comprehensive Automated Machine Learning (AutoML) system that automates the entire machine learning pipeline from data preprocessing to model selection and ensemble building.

## 🚀 Features

- **Automated Data Cleaning**: Intelligent data preprocessing with AutoCleaner
  - Missing value imputation
  - Outlier detection and handling
  - Automatic feature type detection
  - Categorical encoding (OneHot and Frequency)
  - Text feature extraction (TF-IDF)
  - Datetime feature engineering
  - Correlation-based feature removal

- **Feature Selection**: Multi-method feature selection
  - Variance threshold filtering
  - Correlation-based filtering
  - Random Forest importance scoring
  - Mutual Information scoring
  - Combined weighted scoring

- **Model Training**: Support for 8+ machine learning algorithms
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
  - Support Vector Classifier (SVC)
  - K-Nearest Neighbors (KNN)
  - XGBoost
  - LightGBM
  - CatBoost

- **Hyperparameter Tuning**: Automated hyperparameter optimization
  - Randomized Search CV
  - Grid Search CV
  - Configurable search strategies per model

- **Ensemble Methods**: Advanced ensemble building
  - Voting Classifier (hard/soft voting)
  - Stacking Classifier with meta-learner
  - Intelligent model selection and pruning
  - Correlation-based diversity optimization

- **Model Evaluation**: Comprehensive evaluation and selection
  - Accuracy and AUC metrics
  - Leaderboard generation
  - Intelligent base vs ensemble selection

## 📋 Requirements

- Python 3.12 or higher
- pip (Python package installer)

## 🛠️ Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd automl
```

### 2. Activate Virtual Environment

**macOS/Linux:**
```bash
source autoMl/bin/activate
```

**Windows:**
```bash
autoMl\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 📁 Project Structure

```
automl/
├── main.py                 # Main entry point for the AutoML pipeline
├── data_loader.py          # Data loading utilities
├── autoCleaner.py          # Automated data cleaning class
├── feathureSelection.py    # Feature selection module
├── problem_detector.py     # Problem type detection
├── model.py                # Model training and hyperparameter tuning
├── model_config.py         # Model configurations and hyperparameter spaces
├── ensemble_builder.py     # Ensemble model building
├── evaluator.py            # Model evaluation and selection
├── trainer.py              # Training utilities
├── util.py                 # Utility functions
├── requirements.txt        # Python dependencies
├── TECHNICAL_DOCUMENTATION.md  # Detailed technical documentation
└── README.md               # This file
```

## 🚦 Quick Start

### Basic Usage

1. **Prepare your data**: Place your training data in `train.csv` and test data in `test.csv`

2. **Run the pipeline**:
```bash
python main.py
```

The pipeline will automatically:
- Load and split the data
- Clean and preprocess features
- Select important features
- Train multiple models
- Tune hyperparameters
- Build ensemble models
- Select the best model
- Generate predictions

### Example Workflow

```python
from data_loader import load_data_train, load_data_test
from autoCleaner import AutoCleaner
from feathureSelection import FeatureSelection
from model import Model
from ensemble_builder import EnsembleBuilder
from evaluator import Evaluator

# Load data
train_data = load_data_train("train.csv")
test_data = load_data_test("test.csv")

# Clean data
cleaner = AutoCleaner()
X_train_cleaned = cleaner.fit(X_train_raw)
X_test_cleaned = cleaner.transform(X_test_raw)

# Select features
selector = FeatureSelection(X_train_cleaned, y_train)
feature_scores = selector.selection()
top_features = feature_scores.head(20).index.tolist()

# Train models
model = Model(X_train, y_train, X_test, y_test)
best_models = model.apply_model()

# Build ensembles
ensemble_builder = EnsembleBuilder(best_models)
ensemble_results = ensemble_builder.create_and_evaluate(X_train, y_train, X_val, y_val)

# Evaluate and select best model
evaluator = Evaluator(X_train, y_train, X_test, y_test, min_score=0.01)
# ... add results and select final model
```

## 📊 Supported Problem Types

- **Classification**: Binary and multi-class classification
- **Regression**: Continuous target prediction (framework ready)

## ⚙️ Configuration

### Model Configuration

Edit `model_config.py` to customize:
- Model hyperparameter search spaces
- Search strategies (randomized vs grid search)
- Model-specific parameters

### Pipeline Configuration

Edit `main.py` to adjust:
- Train/validation/test split ratios
- Number of top features to select
- Minimum score threshold for ensemble selection
- Random state for reproducibility

## 📈 Performance

The pipeline is optimized for:
- **Speed**: Efficient feature selection and model training
- **Accuracy**: Comprehensive hyperparameter tuning
- **Robustness**: Cross-validation and proper train/test splitting
- **Scalability**: Handles datasets of various sizes

## 🔧 Key Components

### AutoCleaner

Automated data cleaning with scikit-learn compatibility:
- Follows fit/transform pattern
- Prevents data leakage
- Handles schema drift
- Comprehensive metadata tracking

### Feature Selection

Multi-method feature selection:
- Combines Random Forest and Mutual Information scores
- Automatic problem type detection
- Variance and correlation filtering

### Model Training

Automated model selection and tuning:
- Baseline model evaluation
- Top model selection
- Hyperparameter optimization
- Cross-validation scoring

### Ensemble Building

Intelligent ensemble construction:
- Model filtering by performance
- Correlation-based pruning
- Voting and stacking ensembles
- Automatic meta-learner selection

## 📚 Documentation

For detailed technical documentation, see [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project uses open-source libraries with various licenses:
- pandas: BSD License
- numpy: BSD License
- scikit-learn: BSD License
- xgboost: Apache License 2.0
- lightgbm: MIT License
- catboost: Apache License 2.0

## 🐛 Troubleshooting

### Common Issues

1. **Import Errors**
   - Ensure virtual environment is activated
   - Verify all packages are installed: `pip list`
   - Reinstall packages: `pip install -r requirements.txt --force-reinstall`

2. **Memory Issues**
   - Reduce number of features selected
   - Use smaller hyperparameter search spaces
   - Process data in chunks for very large datasets

3. **Model Training Errors**
   - Check data quality and missing values
   - Verify target variable format
   - Ensure sufficient training samples

## 🔮 Future Enhancements

- Deep learning model support (TensorFlow, PyTorch)
- Automated feature engineering
- Model interpretability (SHAP, LIME)
- Advanced hyperparameter optimization (Optuna, Hyperopt)
- Pipeline persistence and versioning
- Web-based dashboard
- Automated report generation

## 📧 Contact

For issues, questions, or contributions, please refer to the project repository or contact the development team.

---

**Last Updated**: January 2025  
**Python Version**: 3.12.7  
**Project Status**: Active Development

