import pandas as pd
import numpy as np
from pathlib import Path


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

INPUT_FILE = (
    PROCESSED_DATA_DIR /
    "disease_symptom_cleaned.csv"
)

OUTPUT_FILE = (
    PROCESSED_DATA_DIR /
    "disease_features.csv"
)


# ==========================================================
# 2. LOAD CLEANED DATA
# ==========================================================

print("=" * 70)
print("STEP 1: LOADING CLEANED DATA")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)

print(f"\nDataset shape: {df.shape}")

print(
    f"Number of diseases: "
    f"{df['disease'].nunique()}"
)


# ==========================================================
# 3. IDENTIFY SYMPTOM COLUMNS
# ==========================================================

print("\n" + "=" * 70)
print("STEP 2: IDENTIFYING SYMPTOM COLUMNS")
print("=" * 70)

symptom_columns = [
    column
    for column in df.columns
    if column.startswith("symptom_")
]

print(
    f"\nNumber of symptom columns: "
    f"{len(symptom_columns)}"
)

print("\nSymptom columns:")

for column in symptom_columns:
    print("-", column)


# ==========================================================
# 4. REMOVE ROWS WITHOUT A DISEASE LABEL
# ==========================================================

print("\n" + "=" * 70)
print("STEP 3: CHECKING TARGET COLUMN")
print("=" * 70)

missing_target = df["disease"].isna().sum()

print(
    f"\nMissing disease labels: "
    f"{missing_target}"
)

if missing_target > 0:

    df = df.dropna(
        subset=["disease"]
    )

    print(
        f"Removed {missing_target} "
        "rows without disease labels."
    )

else:

    print("All records have disease labels.")


# ==========================================================
# 5. CREATE A SET OF ALL UNIQUE SYMPTOMS
# ==========================================================

print("\n" + "=" * 70)
print("STEP 4: EXTRACTING UNIQUE SYMPTOMS")
print("=" * 70)

all_symptoms = set()

for column in symptom_columns:

    symptoms = (
        df[column]
        .dropna()
        .astype(str)
        .str.strip()
        .str.lower()
    )

    all_symptoms.update(
        symptoms.tolist()
    )


# Remove empty values
all_symptoms = {
    symptom
    for symptom in all_symptoms
    if symptom and symptom != "nan"
}

all_symptoms = sorted(all_symptoms)

print(
    f"\nTotal unique symptoms found: "
    f"{len(all_symptoms)}"
)

print("\nFirst 20 symptoms:")

for symptom in all_symptoms[:20]:
    print("-", symptom)


# ==========================================================
# 6. CREATE BINARY SYMPTOM FEATURES
# ==========================================================

print("\n" + "=" * 70)
print("STEP 5: CREATING BINARY SYMPTOM FEATURES")
print("=" * 70)

feature_data = pd.DataFrame(
    0,
    index=df.index,
    columns=all_symptoms,
    dtype=int
)


# Fill 1 when symptom is present
for symptom_column in symptom_columns:

    for index, value in df[symptom_column].items():

        if pd.isna(value):
            continue

        symptom = (
            str(value)
            .strip()
            .lower()
        )

        if symptom in feature_data.columns:

            feature_data.loc[
                index,
                symptom
            ] = 1


# ==========================================================
# 7. ADD TARGET COLUMN
# ==========================================================

feature_data["disease"] = (
    df["disease"]
    .astype(str)
    .str.strip()
)


# ==========================================================
# 8. CHECK FEATURE MATRIX
# ==========================================================

print("\n" + "=" * 70)
print("STEP 6: CHECKING FEATURE MATRIX")
print("=" * 70)

print(
    f"\nFeature matrix shape: "
    f"{feature_data.shape}"
)

print(
    f"Number of symptom features: "
    f"{len(all_symptoms)}"
)

print(
    f"Number of disease classes: "
    f"{feature_data['disease'].nunique()}"
)


# ==========================================================
# 9. CHECK DUPLICATES AFTER FEATURE ENGINEERING
# ==========================================================

print("\n" + "=" * 70)
print("STEP 7: ANALYSING DUPLICATES")
print("=" * 70)

duplicate_feature_rows = (
    feature_data.duplicated().sum()
)

print(
    f"\nDuplicate rows after "
    f"feature engineering: "
    f"{duplicate_feature_rows}"
)


# ==========================================================
# 10. CHECK IDENTICAL SYMPTOM PATTERNS
# ==========================================================

print("\n" + "=" * 70)
print("STEP 8: CHECKING SYMPTOM PATTERNS")
print("=" * 70)

X = feature_data[
    all_symptoms
]

y = feature_data[
    "disease"
]


# Count unique symptom patterns
unique_patterns = X.drop_duplicates().shape[0]

print(
    f"\nTotal records: "
    f"{len(X)}"
)

print(
    f"Unique symptom patterns: "
    f"{unique_patterns}"
)


# ==========================================================
# 11. CHECK WHETHER SAME SYMPTOMS MAP TO MULTIPLE DISEASES
# ==========================================================

print("\n" + "=" * 70)
print("STEP 9: CHECKING SYMPTOM-DISEASE AMBIGUITY")
print("=" * 70)

pattern_groups = (
    feature_data
    .groupby(all_symptoms)["disease"]
    .nunique()
)

ambiguous_patterns = (
    pattern_groups[
        pattern_groups > 1
    ]
)

print(
    f"\nSymptom patterns associated "
    f"with multiple diseases: "
    f"{len(ambiguous_patterns)}"
)


# ==========================================================
# 12. SAVE FEATURE DATA
# ==========================================================

print("\n" + "=" * 70)
print("STEP 10: SAVING FEATURE DATA")
print("=" * 70)

feature_data.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    f"\nFeature dataset saved to:"
)

print(OUTPUT_FILE)


# ==========================================================
# 13. FINAL PREVIEW
# ==========================================================

print("\n" + "=" * 70)
print("FEATURE ENGINEERING COMPLETE")
print("=" * 70)

print("\nFinal dataset shape:")

print(feature_data.shape)

print("\nSample records:")

print(
    feature_data
    .head(5)
    .to_string(index=False)
)

print("\nReady for train/test preparation.")
# ==========================================================
# 14. REMOVE DUPLICATE SYMPTOM PATTERNS
# ==========================================================

print("\n" + "=" * 70)
print("STEP 11: REMOVING DUPLICATE SYMPTOM PATTERNS")
print("=" * 70)

before_deduplication = len(feature_data)

# Keep one record for each unique combination
# of symptoms.
unique_feature_data = (
    feature_data
    .drop_duplicates(
        subset=all_symptoms
    )
    .reset_index(drop=True)
)

after_deduplication = len(unique_feature_data)

removed_rows = (
    before_deduplication -
    after_deduplication
)

print(
    f"\nRecords before deduplication: "
    f"{before_deduplication}"
)

print(
    f"Unique symptom patterns: "
    f"{after_deduplication}"
)

print(
    f"Duplicate records removed: "
    f"{removed_rows}"
)


# ==========================================================
# 15. VERIFY DISEASE LABELS
# ==========================================================

print("\n" + "=" * 70)
print("STEP 12: VERIFYING DISEASE LABELS")
print("=" * 70)

print(
    f"\nDisease classes after deduplication: "
    f"{unique_feature_data['disease'].nunique()}"
)

print("\nDisease distribution:")

print(
    unique_feature_data["disease"]
    .value_counts()
)


# ==========================================================
# 16. SAVE UNIQUE MODELING DATASET
# ==========================================================

UNIQUE_OUTPUT_FILE = (
    PROCESSED_DATA_DIR /
    "disease_features_unique.csv"
)

unique_feature_data.to_csv(
    UNIQUE_OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 70)
print("UNIQUE MODELING DATASET SAVED")
print("=" * 70)

print(
    f"\nSaved to:\n{UNIQUE_OUTPUT_FILE}"
)

print(
    f"\nFinal modeling dataset shape: "
    f"{unique_feature_data.shape}"
)

print("\nReady for train/test splitting.")