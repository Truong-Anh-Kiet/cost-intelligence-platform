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

def xgboost_forecast():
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

        total_df['ma12'] = total_df['Actual Amount'].shift(1).rolling(12, min_periods=1).mean()

        feature_cols = [col for col in total_df.columns if col not in [
            'Month', 'Department', 'Category', 'Region', 'Actual Amount']]
        target_col = 'Actual Amount'

        cutoff_date = '2023-01-01'
        train_df = total_df[total_df['Month'] < cutoff_date]
        test_df = total_df[total_df['Month'] >= cutoff_date]

        X_train = train_df[feature_cols]
        y_train = train_df[target_col]
        X_test = test_df[feature_cols]
        y_test = test_df[target_col]

        model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            objective='reg:squarederror'
        )
        model.fit(X_train, y_train)

        test_df.loc[:, 'xgboost_pred'] = model.predict(X_test)

        mape_xgb = mean_absolute_percentage_error(y_test, test_df['xgboost_pred']) * 100
        rmse_xgb = np.sqrt(mean_squared_error(y_test, test_df['xgboost_pred']))
        logger.info(f"XGBoost backtest (2023) - MAPE: {mape_xgb:.2f}%, RMSE: {rmse_xgb:.0f}")

        mape_ma12 = mean_absolute_percentage_error(y_test, test_df['ma12']) * 100
        logger.info(f"Baseline MA12 backtest (same period) - MAPE: {mape_ma12:.2f}%")

        importance = pd.Series(model.feature_importances_,
                               index=feature_cols).sort_values(ascending=False)
        logger.info(f"Top 10 important features:\n{importance.head(10)}")

        future_dates = pd.date_range(start=total_df['Month'].max() + pd.DateOffset(months=1),
                                     periods=12, freq='MS')
        future_df = pd.DataFrame({'Month': future_dates})

        last_row = total_df.iloc[-1]
        future_features = {}
        for col in feature_cols:
            if 'lag_' in col:
                future_features[col] = last_row['Actual Amount']
            elif 'rolling_' in col:
                future_features[col] = last_row[col]
            else:
                future_features[col] = last_row[col]
        future_df = future_df.assign(**future_features)

        future_df['xgboost_forecast'] = model.predict(future_df[feature_cols])

        forecast_save = future_df[['Month', 'xgboost_forecast']].copy()
        forecast_file = FORECAST_DIR / f"xgboost_forecast_total_{
            datetime.now().strftime('%Y%m%d')
        }.csv"
        forecast_save.to_csv(forecast_file, index=False)
        logger.info(f"XGBoost future forecast saved to {forecast_file}")

        plot_df = pd.concat([total_df[['Month', 'Actual Amount', 'ma12']],
                             test_df[['Month', 'xgboost_pred']].rename(
                                 columns={'xgboost_pred': 'XGBoost Forecast'}),
                             future_df[['Month', 'xgboost_forecast']].rename(
                                 columns={'xgboost_forecast': 'XGBoost Forecast'})])

        plt.figure()
        sns.lineplot(data=plot_df, x='Month', y='Actual Amount',
                     label='Actual Amount', marker='o', color='blue')
        sns.lineplot(data=plot_df, x='Month', y='ma12',
                     label='Baseline MA12', linestyle=':', color='red')
        sns.lineplot(data=plot_df, x='Month', y='XGBoost Forecast',
                     label='XGBoost Forecast', linestyle='--', color='green')
        plt.title('XGBoost vs Baseline MA12 vs Actual (Overall Total)')
        plot_file = PLOTS_DIR / f"xgboost_vs_baseline_total_{datetime.now().strftime('%Y%m%d')}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Comparison plot saved to {plot_file}")

        logger.info("XGBoost phase complete. Check if MAPE better than baseline!")

    except Exception as e:
        logger.error(f"XGBoost error: {e}")
        raise

if __name__ == "__main__":
    xgboost_forecast()
