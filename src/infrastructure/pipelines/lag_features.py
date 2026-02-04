from pathlib import Path
import pandas as pd
import logging
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

FEATURES_DIR = PROJECT_ROOT / "data" / "features"
LATEST_AGG = max(FEATURES_DIR.glob("aggregated_monthly_*.csv"), key=lambda p: p.stat().st_mtime)
LAG_FILE = FEATURES_DIR / f"lag_features_{datetime.now().strftime('%Y%m%d')}.csv"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_lag_features():
    try:
        df = pd.read_csv(LATEST_AGG, parse_dates=['Month'])
        logger.info(f"Loaded {len(df)} rows from latest aggregated: {LATEST_AGG.name}")

        df = df.sort_values(['Month', 'Department', 'Category', 'Region'])

        lag_cols = ['Budget Amount', 'Actual Amount', 'Variance_Amount', 'Variance_Percent']
        lags = [1, 3, 6, 12]

        grouped = df.groupby(['Department', 'Category', 'Region'])

        for lag in lags:
            for col in lag_cols:
                df[f'{col}_lag_{lag}'] = grouped[col].shift(lag)

        df.fillna(0, inplace=True)

        df = df.sort_values(['Month', 'Department', 'Category', 'Region']).reset_index(drop=True)

        df.to_csv(LAG_FILE, index=False)
        logger.info(f"Lag features created and saved to {LAG_FILE}")
        logger.info(f"Rows with lag: {len(df)}")
        logger.info("\nSample head (with lags):\n", df.head(10))

    except Exception as e:
        logger.error(f"Lag features error: {e}")
        raise

if __name__ == "__main__":
    create_lag_features()
