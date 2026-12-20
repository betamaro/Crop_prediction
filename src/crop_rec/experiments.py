"""Tests several VERSIONS of ONE model and compares them fairly. (GIVEN: read it, it is short.)

You choose the model and the versions in my_experiment.py. This file only does the fair testing:
  - every version is trained and graded on the SAME five random 80/20 splits
  - the best version is the one with the highest mean F1-score
  - because we picked the winner using those same five splits, we then CONFIRM it on five NEW splits
    against the plain default version, so a lucky pick shows up
"""
from __future__ import annotations

import time
from typing import Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             top_k_accuracy_score)
from sklearn.model_selection import train_test_split

from .config import INFO_PATH, MODELS_PATH, RUN_SEEDS, TEST_SIZE, TOP_K
from .data import CropDataset
from .models import METRIC_COLUMNS, ModelComparison
from .recommender import CropRecommender

CONFIRM_SEEDS = [10, 11, 12, 13, 14]        # five splits that were NOT used to pick the winner
BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#9aa5b1"


class VersionExperiment:
    """Grades each version of one model over several runs and reports mean +/- std."""

    def __init__(self, make_model: Callable, versions: dict, dataset: CropDataset,
                 seeds=RUN_SEEDS, test_size: float = TEST_SIZE):
        if not versions:
            raise ValueError("versions is empty: write your versions in my_experiment.py first.")
        self.make_model = make_model
        self.versions = dict(versions)               # name -> settings; dict keeps your order
        self.dataset = dataset
        self.seeds = list(seeds)
        self.test_size = test_size
        self.runs_: pd.DataFrame | None = None

    # ---------------------------------------------------------------- grading
    def _grade(self, names: list[str], seeds: list[int]) -> pd.DataFrame:
        X, y = self.dataset.X, self.dataset.y
        rows = []
        for run_no, seed in enumerate(seeds, start=1):
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.test_size, random_state=seed, stratify=y)
            for name in names:
                pipe = self.make_model(**self.versions[name])
                start = time.perf_counter()
                pipe.fit(X_train, y_train)
                seconds = time.perf_counter() - start
                predicted = pipe.predict(X_test)
                top3 = np.nan
                if hasattr(pipe, "predict_proba"):
                    top3 = top_k_accuracy_score(y_test, pipe.predict_proba(X_test), k=TOP_K, labels=pipe.classes_)
                rows.append({
                    "run": run_no, "seed": seed, "version": name,
                    "accuracy": accuracy_score(y_test, predicted),
                    "precision": precision_score(y_test, predicted, average="macro", zero_division=0),
                    "recall": recall_score(y_test, predicted, average="macro", zero_division=0),
                    "f1": f1_score(y_test, predicted, average="macro", zero_division=0),
                    "top3_accuracy": top3,
                    "train_seconds": seconds,
                })
        return pd.DataFrame(rows)

    def run(self) -> pd.DataFrame:
        """Grade every version on every seed. One row per (run, version)."""
        self.runs_ = self._grade(list(self.versions), self.seeds)
        return self.runs_

    @staticmethod
    def _mean_std(runs: pd.DataFrame, order: list[str]) -> pd.DataFrame:
        grouped = runs.groupby("version")[METRIC_COLUMNS + ["train_seconds"]]
        mean, std = grouped.mean(), grouped.std(ddof=1)       # sample std over the runs
        out = mean.add_suffix("_mean").join(std[METRIC_COLUMNS].add_suffix("_std"))
        return out.loc[[v for v in order if v in out.index]]

    def summary(self) -> pd.DataFrame:
        """Mean and standard deviation of each metric, one row per version (in the order you wrote them)."""
        return self._mean_std(self._need_runs(), list(self.versions))

    def best_version(self) -> str:
        """Highest mean F1; if tied, highest mean accuracy."""
        s = self.summary()
        return s.sort_values(["f1_mean", "accuracy_mean"], ascending=False).index[0]

    def confirm(self, challenger: str, baseline: str, seeds=CONFIRM_SEEDS) -> pd.DataFrame:
        """Grade the challenger and the baseline on NEW splits. Same table layout as summary()."""
        names = [baseline] if challenger == baseline else [baseline, challenger]
        runs = self._grade(names, list(seeds))
        self.confirm_runs_ = runs
        return self._mean_std(runs, names)

    def fit_version(self, name: str):
        """Train one version on ALL rows (this is the model the app will use)."""
        pipe = self.make_model(**self.versions[name])
        pipe.fit(self.dataset.X, self.dataset.y)
        return pipe

    def _need_runs(self) -> pd.DataFrame:
        if self.runs_ is None:
            raise RuntimeError("Call run() first.")
        return self.runs_


# ------------------------------------------------------------------------------------ chart
def versions_chart(summary: pd.DataFrame, best: str, model_label: str = "model"):
    """One dot per version (mean F1) with whiskers (std). Best version in orange."""
    names = list(summary.index)
    y = np.arange(len(names))[::-1]                          # first version at the top
    fig, ax = plt.subplots(figsize=(8, 1.6 + 0.55 * len(names)))
    for yi, name in zip(y, names):
        color = ORANGE if name == best else BLUE
        ax.errorbar(summary.loc[name, "f1_mean"], yi, xerr=summary.loc[name, "f1_std"], fmt="o",
                    capsize=4, markersize=8, color=color)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("F1-score on hidden test rows (mean \u00b1 std over 5 runs)")
    ax.set_title(f"Versions of {model_label}: orange = best", fontweight="bold")
    low = (summary["f1_mean"] - summary["f1_std"]).min()
    ax.set_xlim(max(0.0, low - 0.02), min(1.005, (summary["f1_mean"] + summary["f1_std"]).max() + 0.02))
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------ the app
def add_to_app(dataset: CropDataset, name: str, pipeline, make_main: bool = True,
               models_path=MODELS_PATH, info_path=INFO_PATH) -> CropRecommender:
    """Add your chosen version to the models the web app can use (and make it the main one)."""
    if models_path.exists():
        saved = joblib.load(models_path)
        models = dict(saved["models"]) if saved.get("sklearn_version") == sklearn.__version__ else {}
        best = saved.get("best_name")
    else:
        models, best = {}, None
    if not models:
        models = ModelComparison().fit_final(dataset)
        best = None
    models[name] = pipeline
    main = name if make_main or best not in models else best
    recommender = CropRecommender(models, main, dataset.feature_ranges())
    recommender.save(models_path, info_path, extra_info={"rows": len(dataset.df), "features": list(dataset.X.columns),
                                                         "my_version": name})
    return recommender
