from pathlib import Path
import pandas as pd
import logging
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
FEATURES_DIR = PROJECT_ROOT / "data" / "features"
FORECAST_DIR = PROJECT_ROOT / "data" / "forecast"
PLOTS_DIR = PROJECT_ROOT / "data" / "plots"
LATEST_ROLLING = max(FEATURES_DIR.glob("rolling_features_*.csv"), key=lambda p: p.stat().st_mtime)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

sns.set(style="whitegrid", rc={"figure.figsize": (16, 9)})

def prophet_forecast_v4():
    try:
        df = pd.read_csv(LATEST_ROLLING, parse_dates=['Month'])
        logger.info(f"Loaded {len(df)} rows from {LATEST_ROLLING.name}")

        FORECAST_DIR.mkdir(exist_ok=True)
        PLOTS_DIR.mkdir(exist_ok=True)

        total_df = df[
            (df['Department'] == 'Total') &
            (df['Category'] == 'Total') &
            (df['Region'] == 'Total')
        ].copy()
        total_df = total_df[['Month', 'Actual Amount', 'Budget Amount', 'Actual Amount_lag_1',
                            'Budget Amount_lag_1', 'Actual Amount_rolling_mean_12',
                            'Budget Amount_rolling_mean_12']].rename(
            columns={'Month': 'ds', 'Actual Amount': 'y', 'Actual Amount_lag_1': 'actual_lag1',
                     'Budget Amount_lag_1': 'budget_lag1',
                     'Actual Amount_rolling_mean_12': 'actual_ma12',
                     'Budget Amount_rolling_mean_12': 'budget_ma12'}
        )
        total_df = total_df.sort_values('ds').reset_index(drop=True)

        n_points = len(total_df)
        logger.info(f"Total data points: {n_points} months")

        if n_points < 24:
            raise ValueError("Not enough data for Prophet (need at least 24 months)")

        m = Prophet(
            yearly_seasonality=10,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode='additive',
            changepoint_prior_scale=0.01,
            seasonality_prior_scale=10.0
        )
        m.add_regressor('actual_lag1')
        m.add_regressor('budget_lag1')

        m.fit(total_df)

        if n_points >= 36:
            df_cv = cross_validation(
                m,
                initial='365 days',
                period='90 days',
                horizon='180 days'
            )
            df_p = performance_metrics(df_cv)
            logger.info(f"Prophet CV MAPE: {df_p['mape'].mean() * 100:.2f}%," \
                        f"RMSE: {df_p['rmse'].mean():.0f}")
        else:
            logger.warning("Data too short for CV → fallback to single hold-out backtest")
            train_size = int(n_points * 0.8)
            train_df = total_df.iloc[:train_size]
            test_df = total_df.iloc[train_size:]

            m.fit(train_df)
            future_test = test_df[['ds', 'actual_lag1', 'budget_lag1']]
            forecast_test = m.predict(future_test)

            y_true = test_df['y'].values
            y_pred = forecast_test['yhat'].values
            mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
            rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
            logger.info(f"Prophet hold-out MAPE: {mape:.2f}%, RMSE: {rmse:.0f}")

        total_df['ma12'] = total_df['y'].shift(1).rolling(12, min_periods=1).mean()
        valid = ~total_df['ma12'].isna()
        mape_ma12 = np.mean(np.abs((
            total_df['y'][valid] - total_df['ma12'][valid]) / total_df['y'][valid])) * 100
        logger.info(f"Baseline MA12 full period MAPE: {mape_ma12:.2f}%")

        future = m.make_future_dataframe(periods=12, freq='MS')
        last_actual_ma = total_df['actual_ma12'].iloc[-1]
        last_budget_ma = total_df['budget_ma12'].iloc[-1]
        future['actual_lag1'] = last_actual_ma
        future['budget_lag1'] = last_budget_ma
        forecast = m.predict(future)

        future_forecast = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(12)
        future_forecast = future_forecast.rename(
            columns={'ds': 'Month', 'yhat': 'prophet_forecast'})
        forecast_file = FORECAST_DIR / f"prophet_forecast_total_v4_{
            datetime.now().strftime('%Y%m%d')
        }.csv"
        future_forecast.to_csv(forecast_file, index=False)
        logger.info(f"Prophet future forecast saved to {forecast_file}")

        plt.figure()
        sns.lineplot(data=total_df, x='ds', y='y', label='Actual Amount', marker='o', color='blue')
        sns.lineplot(data=forecast, x='ds', y='yhat',
                    label='Prophet Forecast (v4 Tuned Additive + Regressors)',
                    linestyle='--', color='green')
        plt.fill_between(forecast['ds'], forecast['yhat_lower'], forecast['yhat_upper'],
                         alpha=0.2, color='green')
        sns.lineplot(data=total_df, x='ds', y='ma12',
                     label='Baseline MA12', linestyle=':', color='red')
        plt.title('Prophet v4 vs Baseline MA12 vs Actual (Overall Total)')
        plot_file = PLOTS_DIR / f"prophet_v4_vs_baseline_{datetime.now().strftime('%Y%m%d')}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Comparison plot saved to {plot_file}")

        logger.info("Prophet v4 complete. Tuned for stability with higher priors," \
        "smoother regressor estimation, and no extra seasonality layers.")

    except Exception as e:
        logger.error(f"Prophet v4 error: {e}")
        raise

if __name__ == "__main__":
    prophet_forecast_v4()
