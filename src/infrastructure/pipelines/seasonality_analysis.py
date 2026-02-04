from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
import logging
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

FEATURES_DIR = PROJECT_ROOT / "data" / "features"
PLOTS_DIR = PROJECT_ROOT / "data" / "plots"
LATEST_ROLLING = max(FEATURES_DIR.glob("rolling_features_*.csv"), key=lambda p: p.stat().st_mtime)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

plt.style.use('seaborn-v0_8')

def seasonality_analysis():
    try:
        df = pd.read_csv(LATEST_ROLLING, parse_dates=['Month'])
        logger.info(f"Loaded {len(df)} rows from latest rolling: {LATEST_ROLLING.name}")

        PLOTS_DIR.mkdir(exist_ok=True)

        total_df = (
            df[
                (df['Department'] == 'Total') &
                (df['Category'] == 'Total') &
                (df['Region'] == 'Total')
            ]
            .set_index('Month')['Actual Amount']
        )

        stl = STL(total_df, seasonal=13, robust=True)
        result = stl.fit()

        fig = result.plot()
        fig.suptitle('STL Decomposition - Overall Actual Amount')
        fig.set_size_inches(14, 10)
        timestamp = datetime.now().strftime('%Y%m%d')
        overall_stl_plot = PLOTS_DIR / f"overall_stl_decomposition_{timestamp}.png"
        fig.savefig(overall_stl_plot)
        plt.close(fig)
        logger.info(f"Overall STL plot saved to {overall_stl_plot}")

        seasonal_strength = result.seasonal.std() / result.trend.std()
        logger.info(
            f"Seasonal strength overall: {seasonal_strength:.2f} "
            "(>0.5 = strong seasonality)"
        )

        top_depts = df[df['Department'] != 'Total'].groupby('Department')[
            'Actual Amount'].mean().nlargest(3).index

        for dept in top_depts:
            dept_df = df[(df['Department'] == dept) & (df['Category'] == 'Total') &
                         (df['Region'] == 'Total')].set_index('Month')['Actual Amount']

            if len(dept_df) < 24:
                logger.warning(f"Skip {dept} - not enough data")
                continue

            stl = STL(dept_df, seasonal=13, robust=True)
            result = stl.fit()

            fig = result.plot()
            fig.suptitle(f'STL Decomposition - Actual Amount ({dept})')
            fig.set_size_inches(14, 10)
            dept_stl_plot = PLOTS_DIR / f"{dept.lower()}_stl_decomposition_{
                datetime.now().strftime('%Y%m%d')
            }.png"
            fig.savefig(dept_stl_plot)
            plt.close(fig)
            logger.info(f"{dept} STL plot saved to {dept_stl_plot}")

            seasonal_strength = result.seasonal.std() / result.trend.std()
            logger.info(f"Seasonal strength {dept}: {seasonal_strength:.2f}")

        logger.info("Seasonality report: Check plots for seasonal peaks (e.g., Q4 high)." \
        "Strong seasonality if strength >0.5")

    except Exception as e:
        logger.error(f"Seasonality analysis error: {e}")
        raise

if __name__ == "__main__":
    seasonality_analysis()
