from pathlib import Path
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).parent.parent
INPUT_CSV = PROJECT_ROOT / "data" / "clean_dataset_v1.csv"
OUTPUT_FILTERED = PROJECT_ROOT / "data" / "filtered_dataset.csv"

df = pd.read_csv(INPUT_CSV, parse_dates=['Date'])

print("Before outlier filter:")
print("Rows:", len(df))
print("Variance % stats:\n", df['Variance_Percent'].describe())

Q1 = df['Variance_Percent'].quantile(0.25)
Q3 = df['Variance_Percent'].quantile(0.75)
IQR = Q3 - Q1
iqr_lower = Q1 - 1.5 * IQR
iqr_upper = Q3 + 1.5 * IQR
df_iqr = df[(df['Variance_Percent'] >= iqr_lower) & (df['Variance_Percent'] <= iqr_upper)]

df['z_score'] = stats.zscore(df['Variance_Percent'])
df_z = df[abs(df['z_score']) <= 3]

df_clean = df_iqr.merge(df_z, how='inner')

df_clean.to_csv(OUTPUT_FILTERED, index=False)

print("\nAfter filter:")
print("Rows:", len(df_clean))
print("Variance % stats:\n", df_clean['Variance_Percent'].describe())
print(f"Filtered dataset saved to {OUTPUT_FILTERED}")
print("\nSample head:\n", df_clean.head())
