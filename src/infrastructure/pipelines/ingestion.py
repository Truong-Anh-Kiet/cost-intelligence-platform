from pathlib import Path
import pandas as pd
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
import pandera.pandas as pa
from pandera import Check, Column, DataFrameSchema

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

INPUT_CSV = PROJECT_ROOT / "data" / "filtered_dataset.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_FILE = PROCESSED_DIR / f"ingested_data_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "ingestion.log"

LOG_DIR.mkdir(exist_ok=True)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

console_handler = logging.StreamHandler()
console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

file_handler = RotatingFileHandler(LOG_FILE, maxBytes=5*1024*1024, backupCount=5)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

logger.addHandler(console_handler)
logger.addHandler(file_handler)

schema = DataFrameSchema({
    "Date": Column(pa.DateTime, nullable=False),
    "Department": Column(pa.String, nullable=True),
    "Category": Column(pa.String, nullable=True),
    "Region": Column(pa.String, nullable=True),
    "Budget Amount": Column(pa.Float, nullable=False, coerce=True, checks=Check.gt(0)),
    "Actual Amount": Column(pa.Float, nullable=False, coerce=True, checks=Check.ge(0)),
    "Payment Method": Column(pa.String, nullable=True),
    "Transaction ID": Column(pa.String, nullable=False, checks=Check.str_matches(r"^TXN\d+$")),
    "Variance_Amount": Column(pa.Float, nullable=False, coerce=True),
    "Variance_Percent": Column(pa.Float, nullable=False, coerce=True,
                               checks=Check.between(-200, 500)),
}, strict=False)

def ingest_data():
    try:
        df = pd.read_csv(INPUT_CSV, parse_dates=['Date'])
        logger.info(f"Loaded {len(df)} rows from {INPUT_CSV}")

        if 'z_score' in df.columns:
            df = df.drop(columns=['z_score'])
            logger.info("Dropped 'z_score' column from previous outlier filter")

        amount_cols = ['Budget Amount', 'Actual Amount', 'Variance_Amount', 'Variance_Percent']
        df[amount_cols] = df[amount_cols].astype(float)

        df = df.sort_values('Date').reset_index(drop=True)

        try:
            validated_df = schema.validate(df, lazy=True)
            logger.info("Validation success: All rules passed")
        except pa.errors.SchemaErrors as err:
            logger.error("Validation failed! Details:")
            logger.error(err.failure_cases)
            logger.error(err.data)
            raise ValueError("Data validation failed") from err

        PROCESSED_DIR.mkdir(exist_ok=True)
        validated_df.to_csv(PROCESSED_FILE, index=False)
        logger.info(f"Ingested and saved to {PROCESSED_FILE}")

    except Exception as e:
        logger.error(f"Ingestion error: {e}")
        raise

if __name__ == "__main__":
    ingest_data()
