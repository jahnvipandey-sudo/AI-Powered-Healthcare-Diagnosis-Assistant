import pandas as pd
import numpy as np
from pathlib import Path


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# INPUT / OUTPUT FILE
# ==========================================================

INPUT_FILE = RAW_DATA_DIR / "dataset.csv"

OUTPUT_FILE = (
    PROCESSED_DATA_DIR / "disease_symptom_cleaned.csv"
)


# ==========================================================
# LOAD DATA
# ==========================================================

print("=" * 70)
print("STEP 1: LOADING DATASET")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"\nDataset shape: {df.shape}")
print(f"Number of diseases: {df['Disease'].nunique()}")


# ==========================================================
# STANDARDIZE COLUMN NAMES
# ==========================================================

print("\n" + "=" * 70)
print("STEP 2: STANDARDIZING COLUMN NAMES")
print("=" * 70)

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
    .str.replace("-", "_")
)

print("\nColumns:")
print(df.columns.tolist())


# ==========================================================
# CLEAN STRING VALUES
# ==========================================================

print("\n" + "=" * 70)
print("STEP 3: CLEANING TEXT VALUES")
print("=" * 70)

# Remove leading/trailing spaces
for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].str.strip()

# Replace empty strings with NaN
df = df.replace(r"^\s*$", np.nan, regex=True)

print("Text cleaning completed.")


# ==========================================================
# CHECK MISSING VALUES
# ==========================================================

print("\n" + "=" * 70)
print("STEP 4: CHECKING MISSING VALUES")
print("=" * 70)

missing = df.isnull().sum()

missing = missing[missing > 0]

if len(missing) > 0:
    print("\nMissing values:")
    print(missing)
else:
    print("\nNo missing values found.")


# ==========================================================
# CHECK DUPLICATES
# ==========================================================

print("\n" + "=" * 70)
print("STEP 5: CHECKING DUPLICATES")
print("=" * 70)

duplicate_count = df.duplicated().sum()

print(f"\nExact duplicate rows: {duplicate_count}")

print(
    "\nImportant: duplicate rows are NOT removed yet."
)

print(
    "We will evaluate them before model training."
)


# ==========================================================
# CHECK DISEASE DISTRIBUTION
# ==========================================================

print("\n" + "=" * 70)
print("STEP 6: DISEASE DISTRIBUTION")
print("=" * 70)

disease_counts = df["disease"].value_counts()

print(disease_counts)


# ==========================================================
# CLEAN SYMPTOM VALUES
# ==========================================================

print("\n" + "=" * 70)
print("STEP 7: CLEANING SYMPTOM VALUES")
print("=" * 70)

symptom_columns = [
    column
    for column in df.columns
    if column.startswith("symptom_")
]

print("\nNumber of symptom columns:", len(symptom_columns))

for column in symptom_columns:

    df[column] = (
        df[column]
        .astype("string")
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

print("\nSymptom values cleaned.")


# ==========================================================
# REMOVE COMPLETELY EMPTY COLUMNS
# ==========================================================

print("\n" + "=" * 70)
print("STEP 8: REMOVING EMPTY COLUMNS")
print("=" * 70)

before_columns = df.shape[1]

df = df.dropna(axis=1, how="all")

after_columns = df.shape[1]

print(
    f"\nEmpty columns removed: "
    f"{before_columns - after_columns}"
)


# ==========================================================
# SAVE CLEAN DATASET
# ==========================================================

print("\n" + "=" * 70)
print("STEP 9: SAVING CLEAN DATA")
print("=" * 70)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    f"\nClean dataset saved to:\n{OUTPUT_FILE}"
)


# ==========================================================
# FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 70)
print("DATA CLEANING COMPLETE")
print("=" * 70)

print(f"\nFinal shape: {df.shape}")

print(
    f"Unique diseases: {df['disease'].nunique()}"
)

print(
    f"Exact duplicates still present: "
    f"{df.duplicated().sum()}"
)

print("\nReady for feature engineering.")
print("\nFirst 10 cleaned records:")
print(df.head(10).to_string(index=False))