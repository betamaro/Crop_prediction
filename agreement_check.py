"""Do the three models give the same crop, and does the app notice when a field is unlike the real data?
Run:  python agreement_check.py          (about a minute)

It trains the three models on 80% of your cleaned rows, then asks all three the same questions in five situations
and counts how often they name the same crop. The last column is how often the app's "unusual field" check fires.
  A. real rows the models have never seen          (the fair test)
  B. the AVERAGE field of each crop                (what the "Typical ..." buttons use)
  C. random inputs: every column drawn on its own over its whole range   (a stress test: nobody types this)
  D. real unseen rows plus a small change (10% of each column's spread)  (are the answers stable?)
  E. real-looking but invented: each column shuffled on its own, so every value is realistic but the
     COMBINATION is invented                                             (what a careless user might type)
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.crop_rec.config import FEATURES, METRICS_DIR
from src.crop_rec.data import CropDataset
from src.crop_rec.models import ModelComparison
from src.crop_rec.novelty import FieldNoveltyChecker

dataset = CropDataset().load()
X_train, X_test, y_train, y_test = train_test_split(dataset.X, dataset.y, test_size=0.2, stratify=dataset.y,
                                                    random_state=0)
models = ModelComparison.build_models(seed=0)
for model in models.values():
    model.fit(X_train, y_train)
checker = FieldNoveltyChecker(X_train)          # learns what "a real field" looks like from the TRAINING rows only


def agreement(frame: pd.DataFrame) -> dict:
    said = pd.DataFrame({name: model.predict(frame) for name, model in models.items()})
    names = list(said.columns)
    result = {"questions": len(frame), "all 3 agree": (said.nunique(axis=1) == 1).mean()}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            result[f"{a} = {b}"] = (said[a] == said[b]).mean()
    result["flagged unusual"] = checker.unusual_share(frame)
    return result


rng = np.random.default_rng(0)
ranges = dataset.feature_ranges()
random_inputs = pd.DataFrame({name: rng.uniform(ranges.loc[name, "min"], ranges.loc[name, "max"], 2000)
                              for name in FEATURES})
noisy = X_test[FEATURES] + rng.normal(0, 0.10 * X_train[FEATURES].std().values, X_test[FEATURES].shape)
noisy = noisy.clip(lower=ranges["min"], upper=ranges["max"], axis=1)
shuffled = pd.DataFrame({name: rng.permutation(X_test[name].values) for name in FEATURES})

table = pd.DataFrame({
    "A. real unseen rows": agreement(X_test),
    "B. average field of each crop": agreement(dataset.crop_profile()[FEATURES]),
    "C. random inputs (stress test)": agreement(random_inputs),
    "D. real rows + small change": agreement(noisy),
    "E. realistic values, invented combination": agreement(shuffled),
}).T

print("\nHow often the models give the same crop (1.00 = always) and how often the app flags the field as unusual:\n")
print(table.to_string(float_format=lambda v: f"{v:.2f}", formatters={"questions": "{:.0f}".format}))
print("\nAccuracy of each model on the real unseen rows:")
for name, model in models.items():
    print(f"  {name:12s} {(model.predict(X_test) == y_test).mean():.4f}")

METRICS_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(METRICS_DIR / "model_agreement.csv")

agree = table["all 3 agree"]
flag = table["flagged unusual"]
rows = list(table.index)
print("\nWhat this means:")
if agree.iloc[0] < 0.9:
    print(f"  The models agree on real unseen rows only {agree.iloc[0]:.0%} of the time. Send this output to get help.")
else:
    print(f"  Real unseen rows: all three agree {agree.iloc[0]:.0%} of the time, so they are NOT broken.")
    print(f"  Small changes to real rows: they still agree {agree.iloc[3]:.0%}, so answers are "
          f"{'stable' if agree.iloc[3] >= agree.iloc[0] - 0.05 else 'NOT very stable'} when a field moves a little.")
    print(f"  Realistic values in an invented combination: they agree {agree.iloc[4]:.0%}; the app flags "
          f"{flag.iloc[4]:.0%} of these as unusual (and only {flag.iloc[0]:.0%} of real rows).")
    print(f"  Random inputs: they agree only {agree.iloc[2]:.0%}; the app flags {flag.iloc[2]:.0%} of these.")
    print("  Why disagreement is expected there: no real field looks like these, so the data holds no correct answer"
          "\n  and each model extrapolates its own way. The app therefore shows 'all 3 models agree / disagree' and"
          "\n  warns about unusual fields, instead of pretending to be sure. Agreement is not the same as being right.")
print("\nSaved: reports/metrics/model_agreement.csv")
