from pathlib import Path
import pandas as pd
import logging
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
FEATURES_DIR = PROJECT_ROOT / "data" / "features"
FORECAST_DIR = PROJECT_ROOT / "data" / "forecast"
PLOTS_DIR = PROJECT_ROOT / "data" / "plots"
LATEST_ROLLING = max(FEATURES_DIR.glob("rolling_features_*.csv"), key=lambda p: p.stat().st_mtime)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

sns.set(style="whitegrid", rc={"figure.figsize": (16, 9)})

def xgboost_forecast_v3():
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
        total_df = total_df.sort_values('Month').reset_index(drop=True)

        total_df['month'] = total_df['Month'].dt.month
        total_df['month_sin'] = np.sin(2 * np.pi * total_df['month']/12)
        total_df['month_cos'] = np.cos(2 * np.pi * total_df['month']/12)

        min_year = total_df['Month'].dt.year.min()
        total_df['year'] = total_df['Month'].dt.year - min_year

        total_df['quarter'] = total_df['Month'].dt.quarter
        quarter_dummies = pd.get_dummies(total_df['quarter'], prefix='quarter')
        total_df = pd.concat([total_df, quarter_dummies], axis=1)

        total_df['ma12'] = total_df['Actual Amount'].shift(1).rolling(12, min_periods=1).mean()

        feature_cols = [col for col in total_df.columns if col not in [
            'Month', 'Department','Category','Region','Actual Amount', 'ma12', 'month', 'quarter']]
        target_col = 'Actual Amount'

        cutoff_date = '2023-01-01'
        train_df = total_df[total_df['Month'] < cutoff_date].copy()
        test_df = total_df[total_df['Month'] >= cutoff_date].copy()

        X_train = train_df[feature_cols]
        y_train = train_df[target_col]
        X_test = test_df[feature_cols]
        y_test = test_df[target_col]

        model = XGBRegressor(
            n_estimators=500,
            learning_rate=0.01,
            max_depth=4,
            subsample=0.7,
            colsample_bytree=0.7,
            random_state=42,
            objective='reg:squarederror'
        )
        model.fit(X_train, y_train)

        test_df['xgboost_pred'] = model.predict(X_test)

        mape_xgb = mean_absolute_percentage_error(y_test, test_df['xgboost_pred']) * 100
        rmse_xgb = np.sqrt(mean_squared_error(y_test, test_df['xgboost_pred']))
        logger.info(f"XGBoost v3 backtest (2023) - MAPE: {mape_xgb:.2f}%, RMSE: {rmse_xgb:.0f}")

        mape_ma12 = mean_absolute_percentage_error(y_test, test_df['ma12']) * 100
        logger.info(f"Baseline MA12 backtest (same period) - MAPE: {mape_ma12:.2f}%")

        importance = pd.Series(model.feature_importances_,
                               index=feature_cols).sort_values(ascending=False)
        logger.info(f"Top 10 important features:\n{importance.head(10)}")

        history = total_df.copy()
        future_forecasts = []
        for _ in range(12):
            next_month = history['Month'].max() + pd.DateOffset(months=1)
            next_row = pd.DataFrame({'Month': [next_month]})
            next_row['month'] = next_month.month
            next_row['month_sin'] = np.sin(2 * np.pi * next_row['month']/12)
            next_row['month_cos'] = np.cos(2 * np.pi * next_row['month']/12)
            next_row['year'] = next_month.year - min_year
            next_row['quarter'] = next_month.quarter
            quarter_dummies_next = pd.get_dummies(next_row['quarter'], prefix='quarter')
            next_row = pd.concat([next_row, quarter_dummies_next],
                                 axis=1).reindex(columns=total_df.columns,fill_value=0)

            temp_series = history['Actual Amount'].copy()

            last_actual = history['Actual Amount'].iloc[-1]
            for col in feature_cols:
                if col in ['month_sin', 'month_cos', 'year'] or 'quarter' in col:
                    continue
                if 'lag_' in col:
                    next_row[col] = last_actual
                elif 'rolling_' in col:
                    window = int(col.split('_')[-1])
                    if 'mean' in col:
                        rolling_val = temp_series.rolling(window, min_periods=1).mean().iloc[-1]
                        if pd.isna(rolling_val):
                            rolling_val = 0.0
                    elif 'std' in col:
                        rolling_val = temp_series.rolling(window,
                                                          min_periods=1).std().fillna(0).iloc[-1]
                    else:
                        rolling_val = temp_series.rolling(window, min_periods=1).mean().iloc[-1]
                    next_row[col] = rolling_val
                else:
                    next_row[col] = history[col].iloc[-1]

            pred = model.predict(next_row[feature_cols])[0]
            future_forecasts.append({'Month': next_month, 'xgboost_forecast': pred})

            append_row = next_row.copy()
            append_row['Actual Amount'] = pred
            history = pd.concat([history, append_row], ignore_index=True)

        future_df = pd.DataFrame(future_forecasts)

        forecast_save = future_df[['Month', 'xgboost_forecast']].copy()
        forecast_file = FORECAST_DIR / f"xgboost_forecast_total_v3_{
            datetime.now().strftime('%Y%m%d')
        }.csv"
        forecast_save.to_csv(forecast_file, index=False)
        logger.info(f"XGBoost v3 future forecast saved to {forecast_file}")

        plot_df = total_df[['Month', 'Actual Amount', 'ma12']].copy()
        plot_df = pd.concat([
            plot_df,
            test_df[['Month', 'xgboost_pred']].rename(columns={'xgboost_pred': 'XGBoost Forecast'}),
            future_df.rename(columns={'xgboost_forecast': 'XGBoost Forecast'})
        ])

        plt.figure()
        sns.lineplot(data=plot_df, x='Month', y='Actual Amount',
                     label='Actual Amount', marker='o', color='blue')
        sns.lineplot(data=plot_df, x='Month', y='ma12',
                     label='Baseline MA12', linestyle=':', color='red')
        sns.lineplot(data=plot_df, x='Month', y='XGBoost Forecast',
                     label='XGBoost v3 Forecast', linestyle='--', color='green')
        plt.title('XGBoost v3 vs Baseline MA12 vs Actual (Overall Total)')
        plot_file = PLOTS_DIR / f"xgboost_v3_vs_baseline_{datetime.now().strftime('%Y%m%d')}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Comparison plot saved to {plot_file}")

        logger.info("XGBoost v3 complete – added year trend, quarter dummies," \
                    "tuned params for better accuracy!")

    except Exception as e:
        logger.error(f"XGBoost v3 error: {e}")
        raise

if __name__ == "__main__":
    xgboost_forecast_v3()
