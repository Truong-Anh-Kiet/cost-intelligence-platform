from pathlib import Path
import pandas as pd
import logging
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from prophet import Prophet

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

FEATURES_DIR = PROJECT_ROOT / "data" / "features"
FORECAST_DIR = PROJECT_ROOT / "data" / "forecast"
PLOTS_DIR = PROJECT_ROOT / "data" / "plots"
LATEST_ROLLING = max(FEATURES_DIR.glob("rolling_features_*.csv"), key=lambda p: p.stat().st_mtime)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

sns.set(style="whitegrid", rc={"figure.figsize": (16, 9)})

def prophet_forecast():
    try:
        df = pd.read_csv(LATEST_ROLLING, parse_dates=['Month'])
        logger.info(f"Loaded {len(df)} rows from {LATEST_ROLLING.name}")

        FORECAST_DIR.mkdir(exist_ok=True)
        PLOTS_DIR.mkdir(exist_ok=True)

        total_df = df[
            (df['Department'] == 'Total') &
            (df['Category'] == 'Total') &
            (df['Region'] == 'Total')
        ][['Month', 'Actual Amount']].rename(columns={'Month': 'ds', 'Actual Amount': 'y'})
        total_df = total_df.sort_values('ds').reset_index(drop=True)

        if len(total_df) < 24:
            raise ValueError("Not enough data points for Prophet (need at least 24 months)")

        cutoff_date = '2023-01-01'
        train_df = total_df[total_df['ds'] < cutoff_date]
        test_df = total_df[total_df['ds'] >= cutoff_date]

        m = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode='multiplicative',
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10.0
        )
        m.add_country_holidays(country_name='VN')

        m.fit(train_df)

        future = m.make_future_dataframe(periods=12, freq='MS')
        forecast = m.predict(future)

        forecast_test = forecast[forecast['ds'] >= cutoff_date]
        y_true = test_df['y'].values
        y_pred = forecast_test['yhat'].values

        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        logger.info(f"Prophet backtest (2023) - MAPE: {mape:.2f}%, RMSE: {rmse:.0f}")

        total_df['ma12'] = total_df['y'].shift(1).rolling(12, min_periods=1).mean()
        ma12_test = total_df[total_df['ds'] >= cutoff_date]['ma12'].values
        mape_ma12 = np.mean(np.abs((y_true - ma12_test) / y_true)) * 100
        logger.info(f"Baseline MA12 backtest (same period) - MAPE: {mape_ma12:.2f}%")

        future_forecast = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(12)
        future_forecast = future_forecast.rename(columns={
            'ds': 'Month', 'yhat': 'prophet_forecast'})
        forecast_file = FORECAST_DIR / f"prophet_forecast_total_{
            datetime.now().strftime('%Y%m%d')}.csv"
        future_forecast.to_csv(forecast_file, index=False)
        logger.info(f"Prophet future forecast saved to {forecast_file}")

        plt.figure()
        sns.lineplot(data=total_df, x='ds', y='y', label='Actual Amount', marker='o', color='blue')
        sns.lineplot(data=forecast, x='ds', y='yhat',
                     label='Prophet Forecast', linestyle='--', color='green')
        plt.fill_between(forecast['ds'], forecast['yhat_lower'],
                         forecast['yhat_upper'], alpha=0.2, color='green')
        sns.lineplot(data=total_df, x='ds', y='ma12',
                     label='Baseline MA12', linestyle=':', color='red')
        plt.title('Prophet vs Baseline MA12 vs Actual (Overall Total)')
        plt.ylabel('Actual Amount')
        plt.xlabel('Month')
        plt.legend()

        plot_file = PLOTS_DIR / f"prophet_vs_baseline_total_{datetime.now().strftime('%Y%m%d')}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Comparison plot saved to {plot_file}")

        logger.info("Prophet phase complete. If MAPE lower than baseline → success! "
                    "Next: extend to per-Department or add hierarchical reconciliation.")

    except Exception as e:
        logger.error(f"Prophet error: {e}")
        raise

if __name__ == "__main__":
    prophet_forecast()
