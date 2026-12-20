"""How well do the models cope when an input is a little off?   Run:  python robustness_check.py   (3 to 5 minutes)

Real users do not type exact values: 51 instead of 50, 24 degrees instead of 23.7. This script takes real unseen
rows, nudges the inputs by a small random amount, and checks whether each model still names the TRUE crop.
  Part 1: how many crops have an input that hardly varies inside the crop (a fixed value)
  Part 2: accuracy at noise levels 0%, 2.5%, 5%, 10% and 20% of each column's spread (5 runs, mean +/- std)
  Part 3: at 10%, nudge only N, P, K  /  only the other four inputs, to show WHICH inputs make a model fragile
The web app starts with the model that stays most accurate at 10% noise.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from src.crop_rec.config import FEATURES, FIGURES_DIR, METRICS_DIR, RUN_SEEDS, TARGET, TEST_SIZE
from src.crop_rec.data import CropDataset
from src.crop_rec.models import ModelComparison

LEVELS = [0.0, 0.025, 0.05, 0.10, 0.20]
CLIMATE = [f for f in FEATURES if f not in ("N", "P", "K")]
GROUPS = {"all 7 inputs": FEATURES, "only N, P, K": ["N", "P", "K"], "only temperature, humidity, pH, rainfall": CLIMATE}
COLOURS = {"Naive Bayes": "#2B6CB0", "kNN": "#2E8B57", "MLP": "#E0701F"}

dataset = CropDataset().load()
df, ranges = dataset.df, dataset.feature_ranges()

# ---- Part 1: inputs that are (almost) the same for every row of a crop
print("PART 1. Inputs that are almost the same in every row of a crop")
print("        (a crop counts when its rows have at most 2 different values of that input)\n")
for feature in FEATURES:
    fixed = int((df.groupby(TARGET)[feature].nunique() <= 2).sum())
    print(f"  {feature:12s} {fixed:3d} of {df[TARGET].nunique()} crops")

# ---- Parts 2 and 3: nudge real unseen rows, ask the models
by_level, by_input = [], []
print("\nTraining the models 5 times (the MLP is the slow part) ...")
for seed in RUN_SEEDS:
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X, dataset.y, test_size=TEST_SIZE, stratify=dataset.y, random_state=seed)
    models = {name: model.fit(X_train, y_train) for name, model in ModelComparison.build_models(seed).items()}
    spread, rng = X_train[FEATURES].std(), np.random.default_rng(seed)

    def nudge(level, columns):
        X = X_test[FEATURES].copy()
        for column in columns:
            X[column] = X[column] + rng.normal(0, level * spread[column], len(X))
        return X.clip(lower=ranges["min"], upper=ranges["max"], axis=1)

    def score(X_noisy, name):
        predicted = models[name].predict(X_noisy)
        return accuracy_score(y_test, predicted), f1_score(y_test, predicted, average="macro", zero_division=0)

    for level in LEVELS:
        X_noisy = nudge(level, FEATURES)
        for name in models:
            accuracy, f1 = score(X_noisy, name)
            by_level.append({"model": name, "noise": level, "seed": seed, "accuracy": accuracy, "f1": f1})
    for group, columns in GROUPS.items():
        X_noisy = nudge(0.10, columns)
        for name in models:
            by_input.append({"model": name, "noisy_inputs": group, "seed": seed, "accuracy": score(X_noisy, name)[0]})
    print(f"  run {seed + 1} of {len(RUN_SEEDS)} done")

levels = pd.DataFrame(by_level).groupby(["model", "noise"])[["accuracy", "f1"]].agg(["mean", "std"])
levels.columns = [f"{m}_{s}" for m, s in levels.columns]
levels = levels.reset_index()
groups = pd.DataFrame(by_input).groupby(["model", "noisy_inputs"])["accuracy"].agg(["mean", "std"]).reset_index()
groups.columns = ["model", "noisy_inputs", "accuracy_mean", "accuracy_std"]
METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
levels.to_csv(METRICS_DIR / "robustness_summary.csv", index=False)
groups.to_csv(METRICS_DIR / "robustness_by_input.csv", index=False)

print("\nPART 2. Accuracy when every input is nudged (mean +/- std over 5 runs)\n")
print(f"  {'noise level':12s}" + "".join(f"{m:>20s}" for m in COLOURS))
for level in LEVELS:
    cells = []
    for m in COLOURS:
        r = levels[(levels["model"] == m) & np.isclose(levels["noise"], level)].iloc[0]
        cells.append(f"{r['accuracy_mean']:.4f} +/- {r['accuracy_std']:.4f}")
    print(f"  {level:<12.1%}" + "".join(f"{c:>20s}" for c in cells))

print("\nPART 3. Accuracy at 10% noise when only some inputs are nudged\n")
print(f"  {'nudged inputs':42s}" + "".join(f"{m:>14s}" for m in COLOURS))
for group in GROUPS:
    cells = [groups[(groups["model"] == m) & (groups["noisy_inputs"] == group)]["accuracy_mean"].iloc[0] for m in COLOURS]
    print(f"  {group:42s}" + "".join(f"{c:>14.4f}" for c in cells))

# ---- chart
fig, ax = plt.subplots(figsize=(8.5, 5))
for m, colour in COLOURS.items():
    part = levels[levels["model"] == m].sort_values("noise")
    ax.errorbar(range(len(LEVELS)), part["accuracy_mean"], yerr=part["accuracy_std"], marker="o", markersize=7,
                capsize=4, color=colour, label=m)
ax.set_xticks(range(len(LEVELS)), [f"{level:.1%}".replace(".0%", "%") for level in LEVELS])
ax.set_xlabel("Size of the small change to every input (share of the column's spread)")
ax.set_ylabel("Accuracy on hidden test rows (mean ± std over 5 runs)")
ax.set_title("Do the models still name the right crop when the inputs are a little off?", fontweight="bold")
ax.set_ylim(0, 1.02)
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "robustness_check.png", dpi=150)

# ---- plain-language reading
acc0 = {m: levels[(levels["model"] == m) & np.isclose(levels["noise"], 0.0)]["accuracy_mean"].iloc[0] for m in COLOURS}
acc10 = {m: levels[(levels["model"] == m) & np.isclose(levels["noise"], 0.10)]["accuracy_mean"].iloc[0] for m in COLOURS}
steadiest = max(acc10, key=acc10.get)
print("\nWhat this means:")
for m in COLOURS:
    print(f"  {m:12s} {acc0[m]:.3f} on exact rows  ->  {acc10[m]:.3f} with a 10% change  ({acc10[m] - acc0[m]:+.3f})")
print(f"  The model that stays most accurate with small changes: {steadiest}. The web app starts with it.")
fragile = [m for m in COLOURS if acc0[m] - acc10[m] > 0.10]
if fragile:
    print(f"  Fragile (loses more than 10 points when the inputs move a little): {', '.join(fragile)}.")
    for m in fragile:
        only_npk = groups[(groups["model"] == m) & (groups["noisy_inputs"] == "only N, P, K")]["accuracy_mean"].iloc[0]
        only_climate = groups[(groups["model"] == m) &
                              (groups["noisy_inputs"] == "only temperature, humidity, pH, rainfall")]["accuracy_mean"].iloc[0]
        if only_npk < only_climate - 0.1:
            print(f"  {m}: the damage comes from N, P and K ({only_npk:.3f} when only they move, {only_climate:.3f} "
                  "when only the climate inputs move).\n"
                  "  Likely reason (check Part 1): some crops have a FIXED N, P or K. A model that expects exactly that "
                  "value rejects the right crop as soon as the value is off by a little.")
print("\nSaved: reports/metrics/robustness_summary.csv, robustness_by_input.csv, reports/figures/robustness_check.png")
