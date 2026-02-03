from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
CSV_INPUT = PROJECT_ROOT / "data" / "real_budget_actual_data.csv"
DATA_DIR = PROJECT_ROOT / "data"

df = pd.read_csv(CSV_INPUT, parse_dates=['Date'])

dim_date = pd.DataFrame({'full_date': df['Date'].unique()})
dim_date = dim_date.sort_values('full_date').reset_index(drop=True)
dim_date['date_key'] = dim_date.index + 1
dim_date['year'] = dim_date['full_date'].dt.year
dim_date['month'] = dim_date['full_date'].dt.month
dim_date['quarter'] = dim_date['full_date'].dt.quarter
dim_date['day_of_week'] = dim_date['full_date'].dt.day_name()
dim_date.to_csv(DATA_DIR / "dim_date.csv", index=False)

dim_dept = pd.DataFrame({'department_name': df['Department'].dropna().unique()})
dim_dept['dept_key'] = dim_dept.index + 1
dim_dept.to_csv(DATA_DIR / "dim_department.csv", index=False)

dim_cat = pd.DataFrame({'category_name': df['Category'].dropna().unique()})
dim_cat['cat_key'] = dim_cat.index + 1
dim_cat.to_csv(DATA_DIR / "dim_category.csv", index=False)

dim_region = pd.DataFrame({'region_name': df['Region'].dropna().unique()})
dim_region['region_key'] = dim_region.index + 1
dim_region.to_csv(DATA_DIR / "dim_region.csv", index=False)

dim_payment = pd.DataFrame({'payment_method': df['Payment Method'].dropna().unique()})
dim_payment['payment_key'] = dim_payment.index + 1
dim_payment.to_csv(DATA_DIR / "dim_payment_method.csv", index=False)

fact = df.copy()
fact = fact.merge(dim_date[['full_date', 'date_key']], left_on='Date',
                  right_on='full_date', how='left')
fact = fact.merge(dim_dept, left_on='Department', right_on='department_name', how='left')
fact = fact.merge(dim_cat, left_on='Category', right_on='category_name', how='left')
fact = fact.merge(dim_region, left_on='Region', right_on='region_name', how='left')
fact = fact.merge(dim_payment, left_on='Payment Method', right_on='payment_method', how='left')

fact = fact[['Transaction ID', 'date_key', 'dept_key', 'cat_key', 'region_key', 'payment_key',
             'Budget Amount', 'Actual Amount', 'Variance_Amount', 'Variance_Percent']]
fact.rename(columns={'Transaction ID': 'transaction_id'}, inplace=True)
fact.to_csv(DATA_DIR / "fact_cost_transactions.csv", index=False)

print("Schema generated!")
print("Dims:", list(DATA_DIR.glob("dim_*.csv")))
print("Fact:", DATA_DIR / "fact_cost_transactions.csv")
