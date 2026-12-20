"""Look at the cleaned data: class balance, how the features relate, and which features matter.
Run:   python explore_data.py        (after python clean_data.py)

Saves three charts in reports/figures/ and one table in reports/metrics/:
  class_balance.png         how many rows each crop has
  feature_correlation.png   do any two inputs move together?
  feature_distributions.png the spread of each of the 7 inputs
  feature_ranking.csv       how much each input tells you about the crop (mutual information)
Use them in the Dataset section of the report, and use the printed notes for your feature-selection decision.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from src.crop_rec.config import FEATURE_LABELS, FEATURES, FIGURES_DIR, METRICS_DIR, TARGET
from src.crop_rec.data import CropDataset

BLUE = "#2b6cb0"


def class_balance_chart(df):
    counts = df[TARGET].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(8, max(5, 0.22 * len(counts) + 1.5)))
    ax.barh(counts.index, counts.values, color=BLUE)
    ax.set_xlabel("Rows in the cleaned dataset")
    ax.set_title(f"Rows per crop ({len(counts)} crops, {len(df):,} rows)", fontweight="bold")
    ax.tick_params(axis="y", labelsize=7 if len(counts) > 30 else 9)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def correlation_chart(df):
    corr = df[FEATURES].corr()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)))
    ax.set_yticks(range(len(FEATURES)))
    ax.set_xticklabels(FEATURES, rotation=45, ha="right")
    ax.set_yticklabels(FEATURES)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(corr.iloc[i, j]) > 0.6 else "black")
    fig.colorbar(image, ax=ax, label="correlation (-1 to +1)")
    ax.set_title("Do any two inputs move together?", fontweight="bold")
    fig.tight_layout()
    return fig, corr


def distributions_chart(df):
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.5))
    for ax, name in zip(axes.ravel(), FEATURES):
        ax.hist(df[name], bins=30, color=BLUE)
        ax.set_title(FEATURE_LABELS[name].split(" (")[0] if name in "NPK" else name, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Spread of each input (all crops together)", fontweight="bold")
    fig.tight_layout()
    return fig


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    dataset = CropDataset().load()
    df = dataset.df
    info = dataset.summary()
    print(f"{info['rows']:,} rows, {info['crops']} crops, {info['rows_per_crop_min']} to "
          f"{info['rows_per_crop_max']} rows per crop")

    class_balance_chart(df).savefig(FIGURES_DIR / "class_balance.png", dpi=150)
    fig, corr = correlation_chart(df)
    fig.savefig(FIGURES_DIR / "feature_correlation.png", dpi=150)
    distributions_chart(df).savefig(FIGURES_DIR / "feature_distributions.png", dpi=150)

    scores = mutual_info_classif(df[FEATURES], df[TARGET], random_state=0)
    ranking = pd.Series(scores, index=FEATURES).sort_values(ascending=False).rename("mutual_information")
    ranking.round(4).to_csv(METRICS_DIR / "feature_ranking.csv")
    print("\nHow much each input tells you about the crop (higher = more):")
    print(ranking.round(3).to_string())

    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:]
             if abs(corr.loc[a, b]) >= 0.7]
    print("\nPairs of inputs with correlation of 0.7 or more (they carry similar information):")
    print("\n".join(f"  {a} and {b}: {r:.2f}" for a, b, r in pairs) if pairs else "  none")
    ratio = df[TARGET].value_counts().max() / df[TARGET].value_counts().min()
    print(f"\nBiggest crop is {ratio:.1f} times bigger than the smallest: "
          f"{'the data is balanced' if ratio < 1.5 else 'the data is NOT balanced, so look at F1 and recall, not only accuracy'}")
    print("\nFeature selection: with only 7 inputs, drop one only if it is nearly useless (very low score) AND "
          "you test that dropping it does not hurt. Write down what you decided and why.")
    print("Saved: reports/figures/class_balance.png, feature_correlation.png, feature_distributions.png, "
          "reports/metrics/feature_ranking.csv")


if __name__ == "__main__":
    main()
