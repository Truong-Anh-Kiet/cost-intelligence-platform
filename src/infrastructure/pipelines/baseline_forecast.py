from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import logging
from datetime import datetime
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

FEATURES_DIR = PROJECT_ROOT / "data" / "features"
PLOTS_DIR = PROJECT_ROOT / "data" / "plots"
FORECAST_DIR = PROJECT_ROOT / "data" / "forecast"

rolling_files = list(FEATURES_DIR.glob("rolling_features_*.csv"))
if not rolling_files:
    raise FileNotFoundError("No rolling_features_*.csv file found in features directory")
LATEST_ROLLING = max(rolling_files, key=lambda p: p.stat().st_mtime)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

sns.set(style="whitegrid", rc={"figure.figsize": (14, 8)})

def baseline_forecast():
    try:
        df = pd.read_csv(LATEST_ROLLING, parse_dates=['Month'])
        logger.info(f"Loaded {len(df)} rows from latest rolling: {LATEST_ROLLING.name}")

        FORECAST_DIR.mkdir(exist_ok=True)
        PLOTS_DIR.mkdir(exist_ok=True)

        df = df.sort_values(['Month', 'Department', 'Category', 'Region'])

        windows = [3, 6, 12]
        grouped = df.groupby(['Department', 'Category', 'Region'])

        for window in windows:
            df[f'forecast_actual_mean_{window}'] = grouped['Actual Amount'].transform(
                lambda s, w=window: s.shift(1).rolling(window=w, min_periods=1).mean()
            )

        for window in windows:
            forecast_col = f'forecast_actual_mean_{window}'
            actual = df['Actual Amount']
            forecast = df[forecast_col]

            valid = ~forecast.isna()
            n_valid = valid.sum()
            logger.info(f"Window {window} months - Valid points for evaluation: {n_valid}")

            if n_valid == 0:
                logger.warning(f"Window {window}: No valid forecast points → skipping metrics")
                continue

            rmse = np.sqrt(np.mean((actual[valid] - forecast[valid]) ** 2))
            logger.info(f"Window {window} months - RMSE: {rmse:.0f}")

            valid_mape = valid & (actual != 0)
            n_mape = valid_mape.sum()

            if n_mape == 0:
                logger.warning(f"Window {window}: No non-zero actual points → MAPE = NaN")
                mape = np.nan
            else:
                mape = np.mean(np.abs((
                    actual[valid_mape] - forecast[valid_mape]
                    ) / actual[valid_mape])) * 100
                logger.info(f"Window {window} months - MAPE:" \
                            f"{mape:.2f}% (calculated on {n_mape} points)")

        forecast_file = FORECAST_DIR / f"baseline_forecast_{datetime.now().strftime('%Y%m%d')}.csv"
        df.to_csv(forecast_file, index=False)
        logger.info(f"Baseline forecast saved to {forecast_file}")

        total_df = df[
            (df['Department'] == 'Total') &
            (df['Category'] == 'Total') &
            (df['Region'] == 'Total')
        ].copy()

        if total_df.empty:
            logger.warning("No 'Total/Total/Total' row found → skipping overall plot")
        else:
            total_df = total_df.sort_values('Month')

            plt.figure()
            sns.lineplot(data=total_df, x='Month', y='Actual Amount',
                         label='Actual Amount', marker='o')
            for window in windows:
                col = f'forecast_actual_mean_{window}'
                if col in total_df.columns and not total_df[col].isna().all():
                    sns.lineplot(data=total_df, x='Month', y=col,
                                 label=f'Forecast MA {window}m', linestyle='--')
            plt.title('Baseline Moving Average Forecast vs Actual (Overall Total)')
            plt.legend()

            forecast_plot = PLOTS_DIR / f"baseline_forecast_plot_{
                datetime.now().strftime('%Y%m%d')
            }.png"
            plt.savefig(forecast_plot, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"Baseline forecast plot saved to {forecast_plot}")

        logger.info("Baseline forecast completed successfully.")

    except Exception as e:
        logger.error(f"Baseline forecast error: {e}")
        raise

if __name__ == "__main__":
    baseline_forecast()
