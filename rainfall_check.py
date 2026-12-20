"""How much does the rainfall column matter, and does the mixed rainfall scale flatter your scores?
Run:  python rainfall_check.py        (about 5 to 10 minutes; the MLP is the slow part)

Four tests, each with the 3 models and 5 runs (mean +/- std):
  1. all crops,           all 7 inputs         (your normal result)
  2. all crops,           rainfall REMOVED     (how much do the models lean on rainfall?)
  3. the 22 classic crops, all 7 inputs        (here rainfall is on ONE consistent scale)
  4. the 22 classic crops, rainfall REMOVED
The "classic crops" are the ones with exactly 100 rows each: the well-known Crop Recommendation set.
In a hurry? Set SKIP_MLP = True below: it then takes about a minute.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from src.crop_rec.config import FEATURES, FIGURES_DIR, METRICS_DIR, RUN_SEEDS, TARGET, TEST_SIZE
from src.crop_rec.data import CropDataset
from src.crop_rec.models import ModelComparison

CLASSIC_ROWS = 100      # the classic set has exactly 100 rows for each of its 22 crops
SKIP_MLP = False        # True = leave out the slow MLP
COLOURS = {"Naive Bayes": "#2B6CB0", "kNN": "#2E8B57", "MLP": "#E0701F"}

df = CropDataset().load().df
counts = df[TARGET].value_counts()
classic = list(counts[counts == CLASSIC_ROWS].index)
print(f"Crops with exactly {CLASSIC_ROWS} rows: {len(classic)} (the classic set has 22).")

no_rain = [f for f in FEATURES if f != "rainfall"]
tests = {"1. all crops\nall 7 inputs": (df, FEATURES), "2. all crops\nno rainfall": (df, no_rain)}
if 15 <= len(classic) <= 30:
    classic_df = df[df[TARGET].isin(classic)]
    tests["3. classic crops\nall 7 inputs"] = (classic_df, FEATURES)
    tests["4. classic crops\nno rainfall"] = (classic_df, no_rain)
else:
    print("That is not close to 22, so tests 3 and 4 are skipped. Send this output to get help.")

rows = []
for test, (data, columns) in tests.items():
    for seed in RUN_SEEDS:
        X_train, X_test, y_train, y_test = train_test_split(
            data[columns], data[TARGET], test_size=TEST_SIZE, stratify=data[TARGET], random_state=seed)
        for model_name, model in ModelComparison.build_models(seed).items():
            if SKIP_MLP and model_name == "MLP":
                continue
            predicted = model.fit(X_train, y_train).predict(X_test)
            rows.append({"test": test.replace("\n", " "), "model": model_name, "seed": seed,
                         "accuracy": accuracy_score(y_test, predicted),
                         "f1": f1_score(y_test, predicted, average="macro", zero_division=0)})
    print(f"done: {test.replace(chr(10), ' ')}")

runs = pd.DataFrame(rows)
summary = runs.groupby(["test", "model"])[["accuracy", "f1"]].agg(["mean", "std"])
summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
summary = summary.reset_index()
METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
runs.to_csv(METRICS_DIR / "rainfall_check_per_run.csv", index=False)
summary.to_csv(METRICS_DIR / "rainfall_check_summary.csv", index=False)

print("\nResults (mean +/- std over 5 runs):\n")
for _, r in summary.iterrows():
    print(f"  {r['test']:36s} {r['model']:12s} accuracy {r['accuracy_mean']:.4f} +/- {r['accuracy_std']:.4f}"
          f"   F1 {r['f1_mean']:.4f} +/- {r['f1_std']:.4f}")

# ---- chart: one dot per model, whiskers = std
names = list(tests)
models = [m for m in COLOURS if m in set(summary["model"])]
fig, ax = plt.subplots(figsize=(9, 5))
for i, model in enumerate(models):
    part = summary[summary["model"] == model].set_index("test")
    labels = [n.replace("\n", " ") for n in names]
    xs = [k + (i - (len(models) - 1) / 2) * 0.2 for k in range(len(names))]
    ax.errorbar(xs, [part.loc[n, "accuracy_mean"] for n in labels], yerr=[part.loc[n, "accuracy_std"] for n in labels],
                fmt="o", color=COLOURS[model], capsize=4, markersize=8, label=model)
ax.set_xticks(range(len(names)), names)
ax.set_ylabel("Accuracy on hidden test rows (mean ± std over 5 runs)")
ax.set_title("Does the rainfall column (and its mixed scale) drive the scores?", fontweight="bold")
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "rainfall_check.png", dpi=150)

# ---- plain-language reading, from YOUR numbers
print("\nHow to read it:")
acc = summary.set_index(["test", "model"])["accuracy_mean"]
keys = [t.replace("\n", " ") for t in names]
for model in models:
    change_all = acc[(keys[1], model)] - acc[(keys[0], model)]
    line = f"  {model:12s} removing rainfall changes accuracy by {change_all:+.3f} on all crops"
    if len(keys) == 4:
        line += f" and by {acc[(keys[3], model)] - acc[(keys[2], model)]:+.3f} on the classic crops"
    print(line + "  (minus = worse).")
if len(keys) == 4:
    gap = [acc[(keys[0], m)] - acc[(keys[2], m)] for m in models]
    print(f"  With all 7 inputs, accuracy on all crops minus accuracy on the classic crops only: "
          f"{min(gap):+.3f} to {max(gap):+.3f}.")
print("  Reading guide: a bigger loss on all crops than on the classic crops means the mixed rainfall scale is doing"
      " extra work separating crops.\n  A plus sign above (all crops scoring higher than the classic crops) means the extra crops are easier."
      "\n  Report the classic-crops number next to the headline number, and describe both honestly.")
print("\nSaved: reports/metrics/rainfall_check_summary.csv, rainfall_check_per_run.csv, reports/figures/rainfall_check.png")
