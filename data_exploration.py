import pandas as pd
from pathlib import Path


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. FIND ALL CSV FILES
# ==========================================================

csv_files = list(RAW_DATA_DIR.glob("*.csv"))

print("=" * 70)
print("HEALTHCARE DATASET EXPLORATION")
print("=" * 70)

print(f"\nRaw data folder:")
print(RAW_DATA_DIR)

print(f"\nCSV files found: {len(csv_files)}")

for file in csv_files:
    print(f" - {file.name}")


# ==========================================================
# 3. LOAD EACH CSV
# ==========================================================

datasets = {}

for file in csv_files:

    print("\n" + "=" * 70)
    print(f"DATASET: {file.name}")
    print("=" * 70)

    try:

        df = pd.read_csv(file)

        datasets[file.stem] = df

        print("\nShape:")
        print(df.shape)

        print("\nColumns:")
        print(df.columns.tolist())

        print("\nFirst 5 rows:")
        print(df.head())

        print("\nData types:")
        print(df.dtypes)

        print("\nMissing values:")
        print(df.isnull().sum())

        print("\nDuplicate rows:")
        print(df.duplicated().sum())

        print("\nBasic information:")
        df.info()

    except Exception as e:

        print(f"\nERROR while reading {file.name}")
        print(e)


print("\n" + "=" * 70)
# ==========================================================
# 4. CREATE DATASET SUMMARY
# ==========================================================

summary = []

for name, df in datasets.items():

    summary.append({
        "dataset": name,
        "rows": df.shape[0],
        "columns": df.shape[1],
        "duplicate_rows": df.duplicated().sum(),
        "total_missing_values": df.isnull().sum().sum()
    })


summary_df = pd.DataFrame(summary)

summary_path = OUTPUT_DIR / "dataset_summary.csv"

summary_df.to_csv(summary_path, index=False)

print("\nDataset summary saved to:")
print(summary_path)
print("DATASET EXPLORATION COMPLETE")
print("=" * 70)