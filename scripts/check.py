from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
df = pd.read_csv(PROJECT_ROOT / "data" / "real_budget_actual_data.csv")

print("Unique counts:")
print(df[['Department', 'Category', 'Region', 'Payment Method']].nunique())
print("\nMissing counts:")
print(df.isna().sum())
