from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import logging
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

FEATURES_DIR = PROJECT_ROOT / "data" / "features"
PLOTS_DIR = PROJECT_ROOT / "data" / "plots"
ANOMALY_DIR = PROJECT_ROOT / "data" / "anomalies"
LATEST_ROLLING = max(FEATURES_DIR.glob("rolling_features_*.csv"), key=lambda p: p.stat().st_mtime)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

sns.set(style="whitegrid", rc={"figure.figsize": (14, 8)})

def ml_anomaly_detection():
    try:
        df = pd.read_csv(LATEST_ROLLING, parse_dates=['Month'])
        logger.info(f"Loaded {len(df)} rows from latest rolling: {LATEST_ROLLING.name}")

        PLOTS_DIR.mkdir(exist_ok=True)
        ANOMALY_DIR.mkdir(exist_ok=True)

        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        X = df[numeric_cols]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        if_model = IsolationForest(contamination=0.05, random_state=42)
        if_model.fit(X_scaled)

        df['anomaly_score'] = if_model.decision_function(X_scaled)
        df['anomaly_ml'] = if_model.predict(X_scaled) == -1

        min_score = df['anomaly_score'].min()
        max_score = df['anomaly_score'].max()
        df['confidence_score'] = (df['anomaly_score'] - min_score) / (max_score - min_score)
        df['confidence_score'] = 1 - df['confidence_score']
        def ml_severity(row):
            if not row['anomaly_ml']:
                return 'None'
            if row['confidence_score'] > 0.8:
                return 'High'
            if row['confidence_score'] > 0.5:
                return 'Medium'
            return 'Low'

        df['ml_severity'] = df.apply(ml_severity, axis=1)

        ml_flagged = df[df['anomaly_ml']]
        ml_file = ANOMALY_DIR / f"ml_anomalies_{datetime.now().strftime('%Y%m%d')}.csv"
        ml_flagged.to_csv(ml_file, index=False)
        logger.info(f"ML anomalies flagged: {len(ml_flagged)} rows (~5% data)")
        logger.info("Top departments with ML anomalies:" \
                    f"\n{ml_flagged['Department'].value_counts().head()}")
        logger.info(f"ML anomalies saved to {ml_file}")

        plt.figure()
        sns.lineplot(data=df, x='Month', y='Variance_Percent',
                     hue='Department', marker='o', alpha=0.6)
        sns.scatterplot(data=ml_flagged, x='Month', y='Variance_Percent',
                        color='red', s=100, label='ML Anomaly', zorder=5)
        plt.title('Variance % Trend with ML Anomalies (Red Points)')
        ml_plot = PLOTS_DIR / f"ml_anomalies_plot_{datetime.now().strftime('%Y%m%d')}.png"
        plt.savefig(ml_plot)
        plt.close()
        logger.info(f"ML anomaly plot saved to {ml_plot}")

        logger.info("ML anomaly model: Isolation Forest on all features, confidence score," \
        "lower flag rate than statistical.")

    except Exception as e:
        logger.error(f"ML anomaly error: {e}")
        raise

if __name__ == "__main__":
    ml_anomaly_detection()
