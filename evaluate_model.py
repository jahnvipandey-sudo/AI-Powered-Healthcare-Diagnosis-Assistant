import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from sklearn.model_selection import cross_val_score, StratifiedKFold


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

TRAIN_FILE = (
    PROCESSED_DATA_DIR /
    "train_data.csv"
)

TEST_FILE = (
    PROCESSED_DATA_DIR /
    "test_data.csv"
)

MODEL_FILE = (
    MODEL_DIR /
    "disease_model.pkl"
)

FEATURE_FILE = (
    MODEL_DIR /
    "symptom_columns.pkl"
)


# ==========================================================
# 2. LOAD DATA
# ==========================================================

print("=" * 70)
print("PHASE 6 — MODEL VALIDATION & TESTING")
print("=" * 70)

print("\nLoading training data...")

train_data = pd.read_csv(
    TRAIN_FILE
)

print(
    f"Training data shape: "
    f"{train_data.shape}"
)

print("\nLoading test data...")

test_data = pd.read_csv(
    TEST_FILE
)

print(
    f"Testing data shape: "
    f"{test_data.shape}"
)


# ==========================================================
# 3. SEPARATE X AND y
# ==========================================================

X_train = train_data.drop(
    columns=["disease"]
)

y_train = train_data["disease"]

X_test = test_data.drop(
    columns=["disease"]
)

y_test = test_data["disease"]


print("\n" + "=" * 70)
print("DATA PREPARATION")
print("=" * 70)

print(
    f"\nTraining samples: {len(X_train)}"
)

print(
    f"Testing samples: {len(X_test)}"
)

print(
    f"Number of features: {X_train.shape[1]}"
)

print(
    f"Number of disease classes: "
    f"{y_train.nunique()}"
)


# ==========================================================
# 4. LOAD SAVED MODEL
# ==========================================================

print("\n" + "=" * 70)
print("LOADING TRAINED MODEL")
print("=" * 70)

model = joblib.load(
    MODEL_FILE
)

print(
    f"\nModel loaded from:"
)

print(MODEL_FILE)


# ==========================================================
# 5. LOAD FEATURE COLUMNS
# ==========================================================

feature_columns = joblib.load(
    FEATURE_FILE
)

print(
    f"\nSaved feature columns: "
    f"{len(feature_columns)}"
)


# ==========================================================
# 6. VERIFY FEATURE ORDER
# ==========================================================

if list(X_test.columns) != feature_columns:

    print(
        "\nWARNING:"
        " Feature column order does not match."
    )

else:

    print(
        "\nFeature column order verified."
    )


# ==========================================================
# 7. TEST SET PREDICTIONS
# ==========================================================

print("\n" + "=" * 70)
print("TEST SET PREDICTIONS")
print("=" * 70)

y_pred = model.predict(
    X_test
)


# ==========================================================
# 8. BASIC PERFORMANCE METRICS
# ==========================================================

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


print("\n" + "=" * 70)
print("OVERALL TEST PERFORMANCE")
print("=" * 70)

print(
    f"\nAccuracy : {accuracy:.4f}"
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
# 9. CLASSIFICATION REPORT
# ==========================================================

print("\n" + "=" * 70)
print("PER-DISEASE CLASSIFICATION REPORT")
print("=" * 70)

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print("\n")

print(report)


# ==========================================================
# 10. CONFUSION MATRIX
# ==========================================================

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(
    y_test,
    y_pred
)

print(
    f"\nConfusion matrix shape: "
    f"{cm.shape}"
)

print("\nConfusion matrix:")

print(cm)


# ==========================================================
# 11. CROSS VALIDATION
# ==========================================================

print("\n" + "=" * 70)
print("CROSS-VALIDATION")
print("=" * 70)

print(
    "\nRunning 5-fold stratified cross-validation..."
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring="f1_weighted"
)

print("\nCross-validation F1 scores:")

for i, score in enumerate(
    cv_scores,
    start=1
):

    print(
        f"Fold {i}: {score:.4f}"
    )

print(
    f"\nMean CV F1 Score: "
    f"{cv_scores.mean():.4f}"
)

print(
    f"Standard Deviation: "
    f"{cv_scores.std():.4f}"
)


# ==========================================================
# 12. TRAINING VS TEST PERFORMANCE
# ==========================================================

print("\n" + "=" * 70)
print("TRAINING VS TEST PERFORMANCE")
print("=" * 70)

train_predictions = model.predict(
    X_train
)

train_accuracy = accuracy_score(
    y_train,
    train_predictions
)

test_accuracy = accuracy_score(
    y_test,
    y_pred
)

print(
    f"\nTraining Accuracy: "
    f"{train_accuracy:.4f}"
)

print(
    f"Testing Accuracy : "
    f"{test_accuracy:.4f}"
)

print(
    f"\nAccuracy Difference: "
    f"{train_accuracy - test_accuracy:.4f}"
)


# ==========================================================
# 13. CHECK FOR OVERFITTING
# ==========================================================

print("\n" + "=" * 70)
print("OVERFITTING CHECK")
print("=" * 70)

accuracy_difference = (
    train_accuracy -
    test_accuracy
)

if accuracy_difference < 0.05:

    print(
        "\nNo major accuracy gap detected."
    )

elif accuracy_difference < 0.10:

    print(
        "\nModerate difference between "
        "training and testing accuracy."
    )

else:

    print(
        "\nPotential overfitting detected."
    )


# ==========================================================
# 14. FIND WRONG PREDICTIONS
# ==========================================================

print("\n" + "=" * 70)
print("ANALYSING INCORRECT PREDICTIONS")
print("=" * 70)

incorrect_mask = (
    y_test != y_pred
)

incorrect_predictions = (
    X_test.loc[
        incorrect_mask
    ].copy()
)

incorrect_predictions[
    "actual_disease"
] = y_test[
    incorrect_mask
].values

incorrect_predictions[
    "predicted_disease"
] = y_pred[
    incorrect_mask
]

print(
    f"\nIncorrect predictions: "
    f"{len(incorrect_predictions)}"
)

print(
    f"Correct predictions: "
    f"{len(X_test) - len(incorrect_predictions)}"
)

if len(incorrect_predictions) > 0:

    print(
        "\nFirst 10 incorrect predictions:"
    )

    print(
        incorrect_predictions[
            [
                "actual_disease",
                "predicted_disease"
            ]
        ]
        .head(10)
        .to_string(index=False)
    )


# ==========================================================
# 15. SAVE WRONG PREDICTIONS
# ==========================================================

incorrect_file = (
    MODEL_DIR /
    "incorrect_predictions.csv"
)

incorrect_predictions.to_csv(
    incorrect_file,
    index=False
)

print(
    f"\nIncorrect predictions saved to:"
)

print(incorrect_file)


# ==========================================================
# 16. SAVE VALIDATION RESULTS
# ==========================================================

validation_results = pd.DataFrame([
    {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Mean_CV_F1": cv_scores.mean(),
        "CV_Std": cv_scores.std(),
        "Training_Accuracy": train_accuracy,
        "Testing_Accuracy": test_accuracy,
        "Accuracy_Gap": accuracy_difference
    }
])

validation_file = (
    MODEL_DIR /
    "validation_results.csv"
)

validation_results.to_csv(
    validation_file,
    index=False
)

print(
    f"\nValidation results saved to:"
)

print(validation_file)


# ==========================================================
# 17. FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 70)
print("PHASE 6 COMPLETE")
print("=" * 70)

print(
    f"\nTest Accuracy : {accuracy:.4f}"
)

print(
    f"Test F1 Score : {f1:.4f}"
)

print(
    f"Mean CV F1    : {cv_scores.mean():.4f}"
)

print(
    f"Training Acc. : {train_accuracy:.4f}"
)

print(
    f"Testing Acc.  : {test_accuracy:.4f}"
)

print(
    "\nValidation completed successfully."
)

print(
    "\nNext phase: Prediction Pipeline."
)