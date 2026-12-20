"""Train, grade and save everything. Run this once Steps 1-4 are finished:   python train.py

This file is GIVEN. Read it top to bottom: it is the "glue" that uses the classes you wrote, and it
produces the numbers and charts for your report. It does five things:
  1. loads and checks the dataset                      (your CropDataset)
  2. grades Naive Bayes, kNN and MLP over 5 splits      (your ModelComparison)
  3. saves the results as CSV files and PNG charts      (reports/ folder)
  4. picks the best model (highest mean F1)
  5. trains all three on the full data and saves them for the web app   (artifacts/ folder)
"""
import warnings

import matplotlib.pyplot as plt

from src.crop_rec import plots
from src.crop_rec.config import FEATURES, FIGURES_DIR, METRICS_DIR, RUN_SEEDS
from src.crop_rec.data import CropDataset
from src.crop_rec.models import METRIC_COLUMNS, ModelComparison
from src.crop_rec.recommender import CropRecommender

warnings.filterwarnings("ignore", category=UserWarning)   # keep the console readable


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. data
    dataset = CropDataset().load()
    info = dataset.summary()
    print(f"Dataset: {info['rows']} rows, {info['features']} features, {info['crops']} crops, "
          f"{info['rows_per_crop_min']} to {info['rows_per_crop_max']} rows per crop")

    # 2. grade the three models
    comparison = ModelComparison()
    print(f"Grading 3 models over {len(RUN_SEEDS)} runs (80% train / 20% test) ...")
    runs = comparison.evaluate(dataset)
    summary = comparison.summary()

    # 3. save numbers (these CSV files are where your report's tables come from)
    runs.to_csv(METRICS_DIR / "per_run_metrics.csv", index=False)
    summary.to_csv(METRICS_DIR / "summary_mean_std.csv")
    dataset.crop_profile().round(2).to_csv(METRICS_DIR / "crop_average_conditions.csv")
    dataset.df.head(1).to_csv(METRICS_DIR / "sample_row.csv", index=False)   # the "sample row" for the report

    # 3b. save charts (these PNG files go into your report)
    best = comparison.best_model_name()
    matrix, labels = comparison.confusion_[best]
    figures = {
        "model_comparison.png": plots.model_comparison(summary),
        "rainfall_temperature.png": plots.rainfall_temperature_chart(dataset.df),
        "confusion_matrix.png": plots.confusion_matrix_figure(
            matrix, labels, f"Confusion matrix: {best} (run 1, {matrix.sum()} test rows)"),
    }
    for filename, fig in figures.items():
        fig.savefig(FIGURES_DIR / filename, dpi=150)
        plt.close(fig)

    # 4. print a readable table
    print("\nResults (mean +/- std over the runs):")
    for model in summary.index:
        parts = [f"{m}: {summary.loc[model, m + '_mean']:.4f} +/- {summary.loc[model, m + '_std']:.4f}"
                 for m in METRIC_COLUMNS]
        print(f"  {model:12s} " + "   ".join(parts))
    print(f"\nBest model (highest mean F1): {best}")

    # 5. final models trained on all rows, saved for the app
    recommender = CropRecommender(comparison.fit_final(dataset), best, dataset.feature_ranges())
    recommender.save(extra_info={"rows": info["rows"], "features": FEATURES, "runs": len(RUN_SEEDS)})
    print("Saved: artifacts/models.joblib, reports/metrics/*.csv, reports/figures/*.png")
    print("Next:  python -m streamlit run app.py")


if __name__ == "__main__":
    main()
