from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

FEATURES_DIR = PROJECT_ROOT / "data" / "features"
PLOTS_DIR = PROJECT_ROOT / "data" / "plots"
LATEST_ROLLING = max(FEATURES_DIR.glob("rolling_features_*.csv"), key=lambda p: p.stat().st_mtime)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

sns.set(style="whitegrid", palette="husl", rc={"figure.figsize": (14, 8)})

def trend_analysis():
    try:
        df = pd.read_csv(LATEST_ROLLING, parse_dates=['Month'])
        logger.info(f"Loaded {len(df)} rows from latest rolling: {LATEST_ROLLING.name}")

        PLOTS_DIR.mkdir(exist_ok=True)

        total_df = df[(df['Department'] == 'Total') & (df['Category'] == 'Total') &
                      (df['Region'] == 'Total')]

        plt.figure()
        sns.lineplot(data=total_df, x='Month', y='Actual Amount', label='Actual Amount', marker='o')
        sns.lineplot(data=total_df, x='Month', y='Budget Amount', label='Budget Amount', marker='o')
        sns.lineplot(data=total_df, x='Month', y='Variance_Percent', label='Variance %', marker='o',
                     linestyle='--')
        plt.title('Overall Cost Trend (Total)')
        plt.ylabel('Amount / %')
        plt.xlabel('Month')
        plt.legend()
        overall_plot = PLOTS_DIR / f"overall_trend_{datetime.now().strftime('%Y%m%d')}.png"
        plt.savefig(overall_plot)
        plt.close()
        logger.info(f"Overall trend plot saved to {overall_plot}")

        dept_df = df[df['Department'] != 'Total']

        plt.figure()
        sns.lineplot(data=dept_df, x='Month', y='Actual Amount', hue='Department', marker='o')
        plt.title('Actual Amount Trend by Department')
        dept_actual_plot = PLOTS_DIR / f"dept_actual_trend_{datetime.now().strftime('%Y%m%d')}.png"
        plt.savefig(dept_actual_plot)
        plt.close()
        logger.info(f"Department Actual trend plot saved to {dept_actual_plot}")

        plt.figure()
        sns.lineplot(data=dept_df, x='Month', y='Variance_Percent', hue='Department', marker='o')
        plt.title('Variance % Trend by Department')
        dept_variance_plot = PLOTS_DIR / f"dept_variance_trend_{
            datetime.now().strftime('%Y%m%d')
        }.png"
        plt.savefig(dept_variance_plot)
        plt.close()
        logger.info(f"Department Variance trend plot saved to {dept_variance_plot}")

        logger.info("Trend Insights (manual review plots):")
        logger.info("- Check if Actual consistently above/below Budget")
        logger.info("- Look for upward/downward trends in Variance %")
        logger.info("- Identify departments with high volatility")

    except Exception as e:
        logger.error(f"Trend analysis error: {e}")
        raise

if __name__ == "__main__":
    trend_analysis()
