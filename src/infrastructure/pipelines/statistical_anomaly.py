from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import logging
from datetime import datetime
from scipy import stats

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

FEATURES_DIR = PROJECT_ROOT / "data" / "features"
PLOTS_DIR = PROJECT_ROOT / "data" / "plots"
ANOMALY_DIR = PROJECT_ROOT / "data" / "anomalies"
LATEST_ROLLING = max(FEATURES_DIR.glob("rolling_features_*.csv"), key=lambda p: p.stat().st_mtime)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

sns.set(style="whitegrid", rc={"figure.figsize": (14, 8)})

def statistical_anomaly_detection():
    try:
        df = pd.read_csv(LATEST_ROLLING, parse_dates=['Month'])
        logger.info(f"Loaded {len(df)} rows from latest rolling: {LATEST_ROLLING.name}")

        PLOTS_DIR.mkdir(exist_ok=True)
        ANOMALY_DIR.mkdir(exist_ok=True)

        # Z-score and IQR on Variance_Percent
        df['z_score_variance'] = stats.zscore(df['Variance_Percent'])
        Q1 = df['Variance_Percent'].quantile(0.25)
        Q3 = df['Variance_Percent'].quantile(0.75)
        IQR = Q3 - Q1
        iqr_lower = Q1 - 1.5 * IQR
        iqr_upper = Q3 + 1.5 * IQR

        # Flag
        df['anomaly_z'] = abs(df['z_score_variance']) > 3
        df['anomaly_iqr'] = ~df['Variance_Percent'].between(iqr_lower, iqr_upper)
        df['anomaly_flag'] = df['anomaly_z'] | df['anomaly_iqr']

        # Severity
        def severity(row):
            if not row['anomaly_flag']:
                return 'None'
            if abs(row['z_score_variance']) > 5 or abs(row['Variance_Percent']) > 300:
                return 'High'
            if abs(row['z_score_variance']) > 3:
                return 'Medium'
            return 'Low'

        df['severity'] = df.apply(severity, axis=1)

        # Save flagged
        flagged_df = df[df['anomaly_flag']]
        flagged_file = ANOMALY_DIR / f"statistical_anomalies_{
            datetime.now().strftime('%Y%m%d')
        }.csv"
        flagged_df.to_csv(flagged_file, index=False)
        logger.info("Statistical anomalies flagged:" \
                    f"{len(flagged_df)} rows ({len(flagged_df)/len(df)*100:.2f}% data)")
        logger.info("Top departments with anomalies:" \
                    f"\n{flagged_df['Department'].value_counts().head()}")
        logger.info(f"Flagged anomalies saved to {flagged_file}")

        # Plot Variance % with red anomalies
        plt.figure()
        sns.lineplot(data=df, x='Month', y='Variance_Percent',
                     hue='Department', marker='o', alpha=0.6)
        sns.scatterplot(data=flagged_df, x='Month', y='Variance_Percent',
                        color='red', s=100, label='Anomaly', zorder=5)
        plt.title('Variance % Trend with Statistical Anomalies (Red Points)')
        anomaly_plot = PLOTS_DIR / f"statistical_anomalies_plot_{
            datetime.now().strftime('%Y%m%d')
        }.png"
        plt.savefig(anomaly_plot)
        plt.close()
        logger.info(f"Anomaly plot saved to {anomaly_plot}")

        logger.info("Baseline anomalies report: Check red points for high variance spikes." \
        "High severity if |Variance %| >300 or |Z|>5.")

    except Exception as e:
        logger.error(f"Anomaly detection error: {e}")
        raise

if __name__ == "__main__":
    statistical_anomaly_detection()
