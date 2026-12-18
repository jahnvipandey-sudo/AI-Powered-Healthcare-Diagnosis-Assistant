import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DATA_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

INPUT_FILE = (
    PROCESSED_DATA_DIR /
    "disease_features_unique.csv"
)


# ==========================================================
# 2. LOAD DATA
# ==========================================================

print("=" * 70)
print("STEP 1: LOADING MODELING DATASET")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(
    f"\nDataset shape: {df.shape}"
)


# ==========================================================
# 3. SEPARATE FEATURES AND TARGET
# ==========================================================

print("\n" + "=" * 70)
print("STEP 2: SEPARATING X AND y")
print("=" * 70)

X = df.drop(
    columns=["disease"]
)

y = df["disease"]


print(
    f"\nX shape: {X.shape}"
)

print(
    f"y shape: {y.shape}"
)

print(
    f"Number of features: {X.shape[1]}"
)

print(
    f"Number of disease classes: "
    f"{y.nunique()}"
)


# ==========================================================
# 4. STRATIFIED TRAIN/TEST SPLIT
# ==========================================================

print("\n" + "=" * 70)
print("STEP 3: TRAIN/TEST SPLIT")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================================
# 5. CHECK SPLIT
# ==========================================================

print(
    f"\nTraining samples: "
    f"{len(X_train)}"
)

print(
    f"Testing samples: "
    f"{len(X_test)}"
)

print(
    f"\nTraining percentage: "
    f"{len(X_train) / len(X) * 100:.1f}%"
)

print(
    f"Testing percentage: "
    f"{len(X_test) / len(X) * 100:.1f}%"
)


# ==========================================================
# 6. CHECK CLASS DISTRIBUTION
# ==========================================================

print("\n" + "=" * 70)
print("STEP 4: CHECKING CLASS DISTRIBUTION")
print("=" * 70)

print("\nTraining disease distribution:")

print(
    y_train.value_counts()
)

print("\nTesting disease distribution:")

print(
    y_test.value_counts()
)


# ==========================================================
# 7. SAVE TRAINING DATA
# ==========================================================

print("\n" + "=" * 70)
print("STEP 5: SAVING TRAIN/TEST DATA")
print("=" * 70)

train_data = X_train.copy()

train_data["disease"] = y_train.values

test_data = X_test.copy()

test_data["disease"] = y_test.values


train_file = (
    PROCESSED_DATA_DIR /
    "train_data.csv"
)

test_file = (
    PROCESSED_DATA_DIR /
    "test_data.csv"
)


train_data.to_csv(
    train_file,
    index=False
)

test_data.to_csv(
    test_file,
    index=False
)


print(
    f"\nTraining data saved to:\n{train_file}"
)

print(
    f"\nTesting data saved to:\n{test_file}"
)


# ==========================================================
# FINAL MESSAGE
# ==========================================================

print("\n" + "=" * 70)
print("TRAIN/TEST PREPARATION COMPLETE")
print("=" * 70)

print("\nReady for model training.")