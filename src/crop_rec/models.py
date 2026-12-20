"""Training and comparing the three models: Naive Bayes, kNN and MLP."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, top_k_accuracy_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import RUN_SEEDS, TEST_SIZE, TOP_K
from .data import CropDataset

METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1", "top3_accuracy"]


class ModelComparison:
    """Trains the three models, grades them over several runs, and picks the best.

    One "run" = one random 80/20 split of the data (a different seed each time).
    Training on 80% and grading on the hidden 20% shows how the model behaves on
    rows it has never seen. Repeating with 5 different splits shows how stable
    the result is, which is why we report mean +/- standard deviation.
    """

    MODEL_NAMES = ["Naive Bayes", "kNN", "MLP"]

    def __init__(self, seeds=RUN_SEEDS, test_size: float = TEST_SIZE):
        self.seeds = list(seeds)
        self.test_size = test_size
        self.runs_: pd.DataFrame | None = None            # one row per (run, model)
        self.confusion_: dict = {}                         # model -> (matrix, crop names) from the first run

    # ---------------------------------------------------------------- the three models
    @staticmethod
    def build_models(seed: int = 0) -> dict[str, Pipeline]:
        """Each model sits in a Pipeline: first scale the numbers, then classify.

        Scaling (StandardScaler) puts every feature on a similar scale. That matters
        a lot for kNN (distances) and the MLP (training), and does no harm to Naive Bayes.
        Putting it inside the Pipeline means the scaler is fitted on training rows only.
        """
        return {
            # Assumes each feature follows a bell curve within each crop and combines them.
            "Naive Bayes": Pipeline([("scale", StandardScaler()), ("model", GaussianNB())]),
            # Looks at the 5 most similar rows and lets them vote.
            "kNN": Pipeline([("scale", StandardScaler()),
                             ("model", KNeighborsClassifier(n_neighbors=5))]),
            # A small neural network: 7 inputs -> 64 -> 32 -> 22 crops.
            "MLP": Pipeline([("scale", StandardScaler()),
                             ("model", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000,
                                                     random_state=seed))]),
        }

    # ---------------------------------------------------------------- grading
    def evaluate(self, dataset: CropDataset) -> pd.DataFrame:
        """Run every model on every seed and collect the metrics."""
        rows = []
        X, y = dataset.X, dataset.y
        for run_no, seed in enumerate(self.seeds, start=1):
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.test_size, random_state=seed, stratify=y)  # stratify: same crop mix in both parts
            for name, pipe in self.build_models(seed).items():
                start = time.perf_counter()
                pipe.fit(X_train, y_train)
                seconds = time.perf_counter() - start

                predicted = pipe.predict(X_test)
                probabilities = pipe.predict_proba(X_test)
                rows.append({
                    "run": run_no, "seed": seed, "model": name,
                    "accuracy": accuracy_score(y_test, predicted),
                    # "macro" = compute per crop, then average, so every crop counts equally
                    "precision": precision_score(y_test, predicted, average="macro", zero_division=0),
                    "recall": recall_score(y_test, predicted, average="macro", zero_division=0),
                    "f1": f1_score(y_test, predicted, average="macro", zero_division=0),
                    # Is the true crop among the 3 options the app would show?
                    "top3_accuracy": top_k_accuracy_score(y_test, probabilities, k=TOP_K,
                                                          labels=pipe.classes_),
                    "train_seconds": seconds,
                })
                if run_no == 1:  # keep the confusion matrix of the first run for the report
                    self.confusion_[name] = (
                        confusion_matrix(y_test, predicted, labels=pipe.classes_),
                        list(pipe.classes_))
        self.runs_ = pd.DataFrame(rows)
        return self.runs_

    def summary(self) -> pd.DataFrame:
        """Mean and standard deviation of each metric over the runs, one row per model."""
        runs = self._need_runs()
        grouped = runs.groupby("model")[METRIC_COLUMNS]
        mean, std = grouped.mean(), grouped.std(ddof=1)     # sample std over the 5 runs
        out = mean.add_suffix("_mean").join(std.add_suffix("_std"))
        return out.loc[[m for m in self.MODEL_NAMES if m in out.index]]

    def best_model_name(self) -> str:
        """Highest mean F1; if tied, highest mean accuracy."""
        s = self.summary()
        return s.sort_values(["f1_mean", "accuracy_mean"], ascending=False).index[0]

    # ---------------------------------------------------------------- final models for the app
    def fit_final(self, dataset: CropDataset) -> dict[str, Pipeline]:
        """Train every model on ALL rows. These are the models the web app uses."""
        models = self.build_models(seed=0)
        for pipe in models.values():
            pipe.fit(dataset.X, dataset.y)
        return models

    def _need_runs(self) -> pd.DataFrame:
        if self.runs_ is None:
            raise RuntimeError("Call evaluate() first.")
        return self.runs_
