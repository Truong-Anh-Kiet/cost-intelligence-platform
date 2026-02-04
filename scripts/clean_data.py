from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
INPUT_CSV = PROJECT_ROOT / "data" / "real_budget_actual_data.csv"
OUTPUT_CSV = PROJECT_ROOT / "data" / "clean_dataset_v1.csv"

df = pd.read_csv(INPUT_CSV, parse_dates=['Date'])

print("Before cleaning:")
print("Rows:", len(df))
print(df.isna().sum())

df = df.dropna(subset=['Transaction ID'])

categorical_cols = ['Department', 'Category', 'Region', 'Payment Method']
df[categorical_cols] = df[categorical_cols].fillna('Unknown')

duplicates = df.duplicated(subset=['Transaction ID'], keep=False)
print(f"Duplicates found: {duplicates.sum()}")
df = df.drop_duplicates(subset=['Transaction ID'], keep='first')

df.to_csv(OUTPUT_CSV, index=False)

print("\nAfter cleaning:")
print("Rows:", len(df))
print(df.isna().sum())
print(f"Clean dataset saved to {OUTPUT_CSV}")
print("\nSample head:\n", df.head())
