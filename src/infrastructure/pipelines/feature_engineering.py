from pathlib import Path
import pandas as pd
import logging
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LATEST_PROCESSED = max(PROCESSED_DIR.glob("ingested_data_*.csv"), key=lambda p: p.stat().st_mtime)
FEATURES_DIR = PROJECT_ROOT / "data" / "features"
AGGREGATED_FILE = FEATURES_DIR / f"aggregated_monthly_{datetime.now().strftime('%Y%m%d')}.csv"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def aggregate_time():
    try:
        df = pd.read_csv(LATEST_PROCESSED, parse_dates=['Date'])
        logger.info(f"Loaded {len(df)} rows from latest processed: {LATEST_PROCESSED.name}")

        df['Month'] = df['Date'].dt.to_period('M').dt.to_timestamp()

        aggregated = df.groupby(['Month', 'Department', 'Category', 'Region']).agg({
            'Budget Amount': 'sum',
            'Actual Amount': 'sum',
            'Variance_Amount': 'sum',
            'Variance_Percent': 'mean',
        }).reset_index()

        monthly_total = df.groupby('Month').agg({
            'Budget Amount': 'sum',
            'Actual Amount': 'sum',
            'Variance_Amount': 'sum',
        }).reset_index()
        monthly_total['Department'] = 'Total'
        monthly_total['Category'] = 'Total'
        monthly_total['Region'] = 'Total'
        monthly_total['Variance_Percent'] = (
            monthly_total['Variance_Amount'] / monthly_total['Budget Amount']
        ) * 100

        aggregated = pd.concat([aggregated, monthly_total], ignore_index=True)

        aggregated = aggregated.sort_values(['Month', 'Department', 'Category', 'Region'])

        FEATURES_DIR.mkdir(exist_ok=True)
        aggregated.to_csv(AGGREGATED_FILE, index=False)
        logger.info(f"Aggregated monthly data saved to {AGGREGATED_FILE}")
        logger.info(f"Rows aggregated: {len(aggregated)}")
        logger.info("\nSample:\n", aggregated.head(10))

    except Exception as e:
        logger.error(f"Feature engineering error: {e}")
        raise

if __name__ == "__main__":
    aggregate_time()
