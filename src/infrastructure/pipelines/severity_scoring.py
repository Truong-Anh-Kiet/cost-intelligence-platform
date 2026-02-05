from pathlib import Path
import pandas as pd
import logging
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

ANOMALY_DIR = PROJECT_ROOT / "data" / "anomalies"
FEATURES_DIR = PROJECT_ROOT / "data" / "features"
LATEST_STAT = max(ANOMALY_DIR.glob("statistical_anomalies_*.csv"), key=lambda p: p.stat().st_mtime)
LATEST_ML = max(ANOMALY_DIR.glob("ml_anomalies_*.csv"), key=lambda p: p.stat().st_mtime)
LATEST_ROLLING = max(FEATURES_DIR.glob("rolling_features_*.csv"), key=lambda p: p.stat().st_mtime)
LABEL_FILE = ANOMALY_DIR / f"anomaly_labels_{datetime.now().strftime('%Y%m%d')}.csv"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def severity_scoring():
    try:
        df = pd.read_csv(LATEST_ROLLING, parse_dates=['Month'])
        df_stat = pd.read_csv(LATEST_STAT)
        df_ml = pd.read_csv(LATEST_ML)

        logger.info(f"Loaded full df: {len(df)} rows, stat flagged:" \
                    f"{len(df_stat)}, ml flagged: {len(df_ml)}")

        df.set_index(['Month', 'Department', 'Category', 'Region'], inplace=True)
        df['anomaly_flag'] = 0
        df['severity'] = 'None'
        df['confidence_score'] = 0.0
        df['ml_severity'] = 'None'

        df_stat.set_index(['Month', 'Department', 'Category', 'Region'], inplace=True)
        df.loc[df_stat.index, 'anomaly_flag'] = 1
        df.loc[df_stat.index, 'severity'] = df_stat['severity']

        df_ml.set_index(['Month', 'Department', 'Category', 'Region'], inplace=True)
        df.loc[df_ml.index, 'anomaly_flag'] = 1
        df.loc[df_ml.index, 'confidence_score'] = df_ml['confidence_score']
        df.loc[df_ml.index, 'ml_severity'] = df_ml['ml_severity']

        df['severity'] = df['severity'].fillna('None')
        df['ml_severity'] = df['ml_severity'].fillna('None')

        severity_levels = {'None': 0, 'Low': 1, 'Medium': 2, 'High': 3}

        def combine_severity(row):
            stat_level = severity_levels.get(row['severity'], 0)
            ml_level = severity_levels.get(row['ml_severity'], 0)
            max_level = max(stat_level, ml_level)
            for sev, level in severity_levels.items():
                if level == max_level:
                    return sev
            return 'None'

        df['final_severity'] = df.apply(combine_severity, axis=1)

        df.reset_index(inplace=True)

        df.to_csv(LABEL_FILE, index=False)
        logger.info(f"Severity labels saved to {LABEL_FILE}")
        logger.info(f"Final flagged: {df['anomaly_flag'].sum()} rows")
        logger.info(f"Top final severity:\n{df['final_severity'].value_counts()}")

        logger.info("Severity scoring report: Combined statistical + ML," \
        "max severity, average confidence if both flag.")

    except Exception as e:
        logger.error(f"Severity scoring error: {e}")
        raise

if __name__ == "__main__":
    severity_scoring()
