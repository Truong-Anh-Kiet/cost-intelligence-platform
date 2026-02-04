from pathlib import Path
import pandas as pd
import logging
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

FEATURES_DIR = PROJECT_ROOT / "data" / "features"
LATEST_LAG = max(FEATURES_DIR.glob("lag_features_*.csv"), key=lambda p: p.stat().st_mtime)
ROLLING_FILE = FEATURES_DIR / f"rolling_features_{datetime.now().strftime('%Y%m%d')}.csv"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_rolling_features():
    try:
        df = pd.read_csv(LATEST_LAG, parse_dates=['Month'])
        logger.info(f"Loaded {len(df)} rows from latest lag: {LATEST_LAG.name}")

        df = df.sort_values(['Month', 'Department', 'Category', 'Region'])

        rolling_cols = ['Budget Amount', 'Actual Amount', 'Variance_Amount', 'Variance_Percent']
        windows = [3, 6, 12]

        grouped = df.groupby(['Department', 'Category', 'Region'])

        for window in windows:
            for col in rolling_cols:
                df[f'{col}_rolling_mean_{window}'] = grouped[col].transform(
                    lambda s, w=window: s.rolling(window=w, min_periods=1).mean()
                )
                df[f'{col}_rolling_std_{window}'] = grouped[col].transform(
                    lambda s, w=window: s.rolling(window=w, min_periods=1).std()
                )

        df.fillna(0, inplace=True)

        df = df.sort_values(['Month', 'Department', 'Category', 'Region']).reset_index(drop=True)

        df.to_csv(ROLLING_FILE, index=False)
        logger.info(f"Rolling features created and saved to {ROLLING_FILE}")
        logger.info("\nSample head (with rolling):\n", df.head(10))

    except Exception as e:
        logger.error(f"Rolling features error: {e}")
        raise

if __name__ == "__main__":
    create_rolling_features()
