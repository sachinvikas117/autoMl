"""
Main script for automated machine learning pipeline.

This script demonstrates a complete AutoML workflow:
1. Load and split data
2. Clean and preprocess data
3. Feature selection
4. Train multiple models
5. Build and evaluate ensembles
6. Select best model
7. Generate predictions
"""

# ============================================================================
# IMPORTS
# ============================================================================
from data_loader import load_data_train, load_data_test
from autoCleaner import AutoCleaner
from evaluator import Evaluator
from feathureSelection import FeatureSelection
from model import Model
from sklearn.model_selection import train_test_split
from ensemble_builder import EnsembleBuilder
from sklearn.metrics import accuracy_score

# ============================================================================
# CONFIGURATION
# ============================================================================
RANDOM_STATE = 42
TEST_SIZE = 0.2
TOP_N_FEATURES = 20
MIN_SCORE_THRESHOLD = 0.01

# ============================================================================
# DATA LOADING
# ============================================================================
print("=" * 60)
print("STEP 1: Loading Data")
print("=" * 60)

train_data = load_data_train("train.csv")
test_data = load_data_test("test.csv")

X = train_data.drop(columns=["Survived"])
Y = train_data["Survived"].astype(int)  # Ensure integer type for classification

# ============================================================================
# DATA SPLITTING
# ============================================================================
print("\n" + "=" * 60)
print("STEP 2: Splitting Data")
print("=" * 60)

# First split: separate test set (20%)
X_temp, X_test_raw, Y_temp, Y_test = train_test_split(
    X, Y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=Y
)

# Second split: Train (64%), Val (16%)
X_train_raw, X_val_raw, Y_train, Y_val = train_test_split(
    X_temp, Y_temp,
    test_size=TEST_SIZE,  # 20% of 80% = 16% of original
    random_state=RANDOM_STATE,
    stratify=Y_temp
)

print(f"Training set: {X_train_raw.shape[0]} samples")
print(f"Validation set: {X_val_raw.shape[0]} samples")
print(f"Test set: {X_test_raw.shape[0]} samples")

# ============================================================================
# DATA CLEANING
# ============================================================================
print("\n" + "=" * 60)
print("STEP 3: Data Cleaning")
print("=" * 60)

cleaner = AutoCleaner()

# Fit cleaner on training data only (avoid data leakage)
X_train_cleaned = cleaner.fit(X_train_raw)
X_val_cleaned = cleaner.transform(X_val_raw)
X_test_cleaned = cleaner.transform(X_test_raw)
cleaned_test = cleaner.transform(test_data)

print("Data cleaning completed")

# ============================================================================
# FEATURE SELECTION
# ============================================================================
print("\n" + "=" * 60)
print("STEP 4: Feature Selection")
print("=" * 60)

feature_selector = FeatureSelection(df=X_train_cleaned, y=Y_train)
feature_scores = feature_selector.selection()

# Select top features
top_features = feature_scores.head(TOP_N_FEATURES).index.tolist()

# Apply same features to all sets
X_train = X_train_cleaned[top_features]
X_val = X_val_cleaned[top_features]
X_test = X_test_cleaned[top_features]

print(f"Selected top {TOP_N_FEATURES} features")
print(f"Feature names: {top_features}")

# ============================================================================
# MODEL TRAINING
# ============================================================================
print("\n" + "=" * 60)
print("STEP 5: Model Training")
print("=" * 60)

model = Model(X_train, Y_train, X_test, Y_test)
baseline_score = model.baseline()
best_models = model.apply_model()

print(f"Baseline score: {baseline_score:.4f}")
print(f"Trained {len(best_models)} models")

# ============================================================================
# MODEL EVALUATION
# ============================================================================
print("\n" + "=" * 60)
print("STEP 6: Model Evaluation")
print("=" * 60)

evaluator = Evaluator(X_train, Y_train, X_test, Y_test, min_score=MIN_SCORE_THRESHOLD)

# Add base models to evaluator
for name, (model_obj, score) in best_models.items():
    evaluator.add_result(name, model_obj, X_val, Y_val)

# ============================================================================
# ENSEMBLE BUILDING
# ============================================================================
print("\n" + "=" * 60)
print("STEP 7: Building Ensembles")
print("=" * 60)

ensemble_builder = EnsembleBuilder(best_models)
ensemble_results = ensemble_builder.create_and_evaluate(X_train, Y_train, X_val, Y_val)

# Add ensemble models to evaluator
evaluator.add_result('Voting Ensemble', ensemble_results['results']['voting']['model'], X_val, Y_val)
evaluator.add_result('Stacking Ensemble', ensemble_results['results']['stacking']['model'], X_val, Y_val)

# ============================================================================
# FINAL MODEL SELECTION
# ============================================================================
print("\n" + "=" * 60)
print("STEP 8: Final Model Selection")
print("=" * 60)

sorted_leaderboard = evaluator.get_leaderboard()

# Find best base model and best ensemble model
best_base_model = None
best_ensemble_model = None

for model_result in sorted_leaderboard:
    if 'Ensemble' in model_result.name:
        if best_ensemble_model is None:
            best_ensemble_model = model_result
    else:
        if best_base_model is None:
            best_base_model = model_result

# Compare and select final model
if best_base_model and best_ensemble_model:
    selected_model = evaluator.choose_final_model(best_base_model, best_ensemble_model)
elif best_base_model:
    selected_model = best_base_model
elif best_ensemble_model:
    selected_model = best_ensemble_model
else:
    raise ValueError("No models found in leaderboard")

print(f"\n✓ Selected Model: {selected_model.name}")
print(f"  Validation Accuracy: {selected_model.accuracy:.4f}")
if selected_model.auc:
    print(f"  Validation AUC: {selected_model.auc:.4f}")

# ============================================================================
# TEST SET EVALUATION
# ============================================================================
print("\n" + "=" * 60)
print("STEP 9: Test Set Evaluation")
print("=" * 60)

test_predictions = selected_model.model.predict(X_test)
test_accuracy = accuracy_score(Y_test, test_predictions)

print(f"Test Set Accuracy: {test_accuracy:.4f}")

# ============================================================================
# PREDICTIONS ON TEST DATA
# ============================================================================
print("\n" + "=" * 60)
print("STEP 10: Generating Predictions on Test Data")
print("=" * 60)

test_data_processed = cleaned_test[top_features]
test_data_predictions = selected_model.model.predict(test_data_processed)

print(f"Generated {len(test_data_predictions)} predictions on test.csv")
print(f"Sample predictions (first 10): {test_data_predictions[:10]}")

print("\n" + "=" * 60)
print("Pipeline completed successfully!")
print("=" * 60)
