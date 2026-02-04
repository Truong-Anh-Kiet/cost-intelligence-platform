from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import logging
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

FEATURES_DIR = PROJECT_ROOT / "data" / "features"
PLOTS_DIR = PROJECT_ROOT / "data" / "plots"
LATEST_ROLLING = max(FEATURES_DIR.glob("rolling_features_*.csv"), key=lambda p: p.stat().st_mtime)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

sns.set(style="whitegrid")

def correlation_analysis():
    try:
        df = pd.read_csv(LATEST_ROLLING, parse_dates=['Month'])
        logger.info(f"Loaded {len(df)} rows from latest rolling: {LATEST_ROLLING.name}")

        PLOTS_DIR.mkdir(exist_ok=True)

        numeric_df = df.select_dtypes(include=['float64', 'int64'])

        base_cols = ['Budget Amount', 'Actual Amount', 'Variance_Amount', 'Variance_Percent']
        lag_cols = [c for c in numeric_df.columns if 'lag_' in c]
        rolling_cols = [c for c in numeric_df.columns if 'rolling_' in c]

        groups = {
            "Base Features": base_cols,
            "Lag Features": lag_cols,
            "Rolling Features": rolling_cols
        }

        for group_name, cols in groups.items():
            if not cols:
                continue
            corr = numeric_df[cols].corr()

            plt.figure(figsize=(32, 28))
            sns.heatmap(corr, annot=True, fmt=".2f", cmap='Blues', center=0,
                        linewidths=.5, annot_kws={"size": 12}, cbar_kws={"shrink": 0.8})
            plt.title(f'Correlation Heatmap - {group_name}', fontsize=20)
            plt.xticks(rotation=90, fontsize=12)
            plt.yticks(rotation=0, fontsize=12)
            plt.tick_params(axis='both', which='major', labelsize=12)
            plot_filename = (
                f"corr_{group_name.lower().replace(' ', '_')}_"
                f"{datetime.now().strftime('%Y%m%d')}.png"
            )
            plot_file = PLOTS_DIR / plot_filename
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"{group_name} heatmap saved to {plot_file}")

        full_corr = numeric_df.corr().stack()
        high_corr = (
            full_corr[abs(full_corr) > 0.8][full_corr != 1.0]
            .sort_values(ascending=False, key=abs)
        )
        logger.info("Top high correlations (>0.8 abs):")
        logger.info(high_corr.head(20).to_string())

        logger.info("Correlation insights: High corr lag/rolling same column (redundant)." \
        "Variance_Percent low corr – good for anomaly.")

    except Exception as e:
        logger.error(f"Correlation analysis error: {e}")
        raise

if __name__ == "__main__":
    correlation_analysis()
