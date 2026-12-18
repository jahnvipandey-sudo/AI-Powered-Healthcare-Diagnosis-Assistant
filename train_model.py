import pandas as pd
import numpy as np

from pathlib import Path
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DATA_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

MODEL_DIR = (
    PROJECT_ROOT / "models"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


TRAIN_FILE = (
    PROCESSED_DATA_DIR /
    "train_data.csv"
)

TEST_FILE = (
    PROCESSED_DATA_DIR /
    "test_data.csv"
)


# ==========================================================
# 2. LOAD TRAINING AND TEST DATA
# ==========================================================

print("=" * 70)
print("PHASE 5 — MODEL TRAINING")
print("=" * 70)

print("\nLoading training data...")

train_data = pd.read_csv(
    TRAIN_FILE
)

print(
    f"Training dataset shape: "
    f"{train_data.shape}"
)

print("\nLoading test data...")

test_data = pd.read_csv(
    TEST_FILE
)

print(
    f"Testing dataset shape: "
    f"{test_data.shape}"
)


# ==========================================================
# 3. SEPARATE FEATURES AND TARGET
# ==========================================================

print("\n" + "=" * 70)
print("STEP 1: SEPARATING FEATURES AND TARGET")
print("=" * 70)

X_train = train_data.drop(
    columns=["disease"]
)

y_train = train_data["disease"]

X_test = test_data.drop(
    columns=["disease"]
)

y_test = test_data["disease"]


print(
    f"\nX_train shape: {X_train.shape}"
)

print(
    f"y_train shape: {y_train.shape}"
)

print(
    f"X_test shape: {X_test.shape}"
)

print(
    f"y_test shape: {y_test.shape}"
)

print(
    f"\nNumber of symptoms/features: "
    f"{X_train.shape[1]}"
)

print(
    f"Number of disease classes: "
    f"{y_train.nunique()}"
)


# ==========================================================
# 4. DEFINE MODELS
# ==========================================================

print("\n" + "=" * 70)
print("STEP 2: DEFINING MACHINE LEARNING MODELS")
print("=" * 70)

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=2000
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced"
        ),

    "Decision Tree":
        DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced"
        ),

    "Naive Bayes":
        MultinomialNB()
}


# ==========================================================
# 5. TRAIN AND EVALUATE MODELS
# ==========================================================

print("\n" + "=" * 70)
print("STEP 3: TRAINING MODELS")
print("=" * 70)

results = []

trained_models = {}


for model_name, model in models.items():

    print("\n" + "-" * 60)

    print(
        f"Training: {model_name}"
    )

    # Train model
    model.fit(
        X_train,
        y_train
    )

    # Predict test data
    y_pred = model.predict(
        X_test
    )

    # Calculate metrics
    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    trained_models[
        model_name
    ] = model

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1 Score : {f1:.4f}"
    )


# ==========================================================
# 6. CREATE MODEL COMPARISON TABLE
# ==========================================================

print("\n" + "=" * 70)
print("STEP 4: MODEL COMPARISON")
print("=" * 70)

results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print(
    "\n"
)

print(
    results_df.to_string(
        index=False
    )
)


# ==========================================================
# 7. SELECT BEST MODEL
# ==========================================================

best_model_name = (
    results_df.iloc[0]["Model"]
)

best_model = trained_models[
    best_model_name
]

best_f1 = (
    results_df.iloc[0]["F1 Score"]
)

print("\n" + "=" * 70)
print("STEP 5: BEST MODEL")
print("=" * 70)

print(
    f"\nBest model: "
    f"{best_model_name}"
)

print(
    f"Best F1 Score: "
    f"{best_f1:.4f}"
)


# ==========================================================
# 8. DETAILED CLASSIFICATION REPORT
# ==========================================================

print("\n" + "=" * 70)
print("STEP 6: CLASSIFICATION REPORT")
print("=" * 70)

best_predictions = (
    best_model.predict(
        X_test
    )
)

print(
    classification_report(
        y_test,
        best_predictions,
        zero_division=0
    )
)


# ==========================================================
# 9. CONFUSION MATRIX
# ==========================================================

print("\n" + "=" * 70)
print("STEP 7: CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    y_test,
    best_predictions
)

print(
    "\nConfusion matrix shape:",
    cm.shape
)

print("\nConfusion matrix:")

print(cm)


# ==========================================================
# 10. SAVE BEST MODEL
# ==========================================================

print("\n" + "=" * 70)
print("STEP 8: SAVING MODEL")
print("=" * 70)

model_file = (
    MODEL_DIR /
    "disease_model.pkl"
)

joblib.dump(
    best_model,
    model_file
)

print(
    f"\nModel saved to:"
)

print(model_file)


# ==========================================================
# 11. SAVE FEATURE COLUMNS
# ==========================================================

feature_columns = (
    X_train.columns.tolist()
)

feature_columns_file = (
    MODEL_DIR /
    "symptom_columns.pkl"
)

joblib.dump(
    feature_columns,
    feature_columns_file
)

print(
    f"\nSymptom columns saved to:"
)

print(feature_columns_file)


# ==========================================================
# 12. SAVE MODEL RESULTS
# ==========================================================

results_file = (
    MODEL_DIR /
    "model_comparison.csv"
)

results_df.to_csv(
    results_file,
    index=False
)

print(
    f"\nModel comparison saved to:"
)

print(results_file)


# ==========================================================
# FINAL
# ==========================================================

print("\n" + "=" * 70)
print("MODEL TRAINING COMPLETE")
print("=" * 70)

print(
    f"\nSelected model: "
    f"{best_model_name}"
)

print(
    f"F1 Score: "
    f"{best_f1:.4f}"
)

print(
    "\nFiles created:"
)

print(
    "1. models/disease_model.pkl"
)

print(
    "2. models/symptom_columns.pkl"
)

print(
    "3. models/model_comparison.csv"
)

print(
    "\nModel is ready for the backend integration phase."
)