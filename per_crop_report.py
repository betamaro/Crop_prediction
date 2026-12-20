"""How well does the model do on EACH crop, and do the small crops do worse?   Run:   python per_crop_report.py

Your crops are very uneven (the biggest has about 40 times more rows than the smallest), so one overall score can
hide poor results on small crops. This script grades the best model crop by crop, using the same five 80/20 splits as
everywhere else, and answers the question with numbers.

Which model: your own best version from my_experiment.py if you have run it, otherwise the best of the three
default models from train.py.

Saves:  reports/metrics/per_crop_results.csv     one row per crop: rows, recall, precision, F1
        reports/figures/recall_vs_rows.png       recall of each crop against how many rows it has
"""
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from src.crop_rec.config import FIGURES_DIR, METRICS_DIR, RUN_SEEDS, TARGET, TEST_SIZE
from src.crop_rec.data import CropDataset
from src.crop_rec.models import ModelComparison

warnings.filterwarnings("ignore")
BLUE, ORANGE = "#2b6cb0", "#dd6b20"


def pick_model():
    """Return (label, function that builds a fresh untrained model for a given seed)."""
    versions_file = METRICS_DIR / "versions_summary.csv"
    if versions_file.exists():
        import my_experiment as mine
        best = pd.read_csv(versions_file, index_col=0)["f1_mean"].idxmax()
        return f"My {mine.MODEL_LABEL}: {best}", lambda seed: mine.make_model(**mine.VERSIONS[best])
    summary = pd.read_csv(METRICS_DIR / "summary_mean_std.csv", index_col=0)
    best = summary["f1_mean"].idxmax()
    return best, lambda seed: ModelComparison.build_models(seed)[best]


def main() -> None:
    dataset = CropDataset().load()
    X, y = dataset.X, dataset.y
    label, build = pick_model()
    print(f"Grading '{label}' crop by crop over {len(RUN_SEEDS)} runs ...")

    truth, guess = [], []
    for seed in RUN_SEEDS:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=seed, stratify=y)
        model = build(seed)
        model.fit(X_train, y_train)
        truth += list(y_test)
        guess += list(model.predict(X_test))

    crops = dataset.crops
    precision, recall, f1, support = precision_recall_fscore_support(truth, guess, labels=crops, zero_division=0)
    rows = y.value_counts()
    table = pd.DataFrame({"rows_in_dataset": [int(rows[c]) for c in crops], "test_cases": support,
                          "recall": recall, "precision": precision, "f1": f1}, index=crops)
    table.index.name = "crop"
    table = table.sort_values("rows_in_dataset")
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(METRICS_DIR / "per_crop_results.csv")

    print("\nThe 8 crops with the LOWEST recall (recall = of the real rows of this crop, how many did the model find):")
    print(table.sort_values("recall").head(8).round(3).to_string())
    third = len(table) // 3
    small, large = table.iloc[:third], table.iloc[-third:]
    print(f"\nSmallest third of crops ({int(small['rows_in_dataset'].min())} to {int(small['rows_in_dataset'].max())} rows): "
          f"average recall {small['recall'].mean():.3f}")
    print(f"Largest third of crops  ({int(large['rows_in_dataset'].min())} to {int(large['rows_in_dataset'].max())} rows): "
          f"average recall {large['recall'].mean():.3f}")
    rho = table["rows_in_dataset"].corr(table["recall"], method="spearman")
    print(f"Rank correlation between rows and recall: {rho:.2f}  (near 0 = size does not matter; "
          "clearly positive = small crops do worse)")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(table["rows_in_dataset"], table["recall"], color=BLUE, s=36, alpha=0.85)
    for k, (crop, r) in enumerate(table.sort_values("recall").head(5).iterrows()):   # names spread out so they never overlap
        ax.annotate(crop, (r["rows_in_dataset"], r["recall"]), textcoords="offset points", xytext=(48, (k - 2) * 15),
                    fontsize=8, va="center", arrowprops=dict(arrowstyle="-", color="#9aa5b1", lw=0.8))
    ax.set_xscale("log")
    ax.set_xlabel("Rows of the crop in the dataset (log scale)")
    ax.set_ylabel("Recall of the crop")
    ax.set_ylim(-0.02, 1.03)
    ax.set_title(f"Do small crops do worse?  ({label})", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "recall_vs_rows.png", dpi=150)
    print("\nSaved: reports/metrics/per_crop_results.csv, reports/figures/recall_vs_rows.png")


if __name__ == "__main__":
    main()
