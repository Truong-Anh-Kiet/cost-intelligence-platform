from pathlib import Path
import pandas as pd

# Tự động lấy root project
SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent

EXCEL_FILE = PROJECT_ROOT / "data" / "Budget_vs_Actual_Data.xlsx"

if not EXCEL_FILE.exists():
    raise FileNotFoundError(f"File at {EXCEL_FILE}")

df = pd.read_excel(EXCEL_FILE, sheet_name='Sheet1')

if not pd.api.types.is_datetime64_any_dtype(df['Date']):
    df['Date'] = pd.to_datetime(df['Date'], unit='d', origin='1899-12-30', errors='coerce')
else:
    print("Date column already datetime, skipping conversion")

df['Variance_Amount'] = df['Actual Amount'] - df['Budget Amount']
df['Variance_Percent'] = (df['Variance_Amount'] / df['Budget Amount'].replace(0, 1)) * 100

CSV_OUTPUT = PROJECT_ROOT / "data" / "real_budget_actual_data.csv"
CSV_OUTPUT.parent.mkdir(exist_ok=True)
df.to_csv(CSV_OUTPUT, index=False)

print(f"Total rows: {len(df)}")
print("Date range:", df['Date'].min(), "to", df['Date'].max())
print("\nDepartments unique:", df['Department'].unique().tolist())
print("Categories unique:", df['Category'].unique().tolist())
print("Regions unique:", df['Region'].unique().tolist())
print("\nVariance % stats:")
print(df['Variance_Percent'].describe())
print("\nSample head:")
print(df.head())
