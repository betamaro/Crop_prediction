"""Turns the trained models into crop recommendations for the web app."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .config import (FEATURE_LABELS, FEATURES, INFO_PATH, MODELS_PATH, PHYSICAL_LIMITS, TOP_K)
from .data import CropDataset
from .models import ModelComparison


@dataclass
class Recommendation:
    """One suggested crop and how sure the model is (0 to 1)."""
    crop: str
    probability: float


class CropRecommender:
    """Holds the three trained models and answers: which crop suits these conditions?

    The model that scored best in the 5-run comparison is the "main" model. The other
    two are kept so the app can show whether they agree.
    """

    def __init__(self, models: dict, best_name: str, feature_ranges: pd.DataFrame):
        if best_name not in models:
            raise ValueError(f"Unknown model '{best_name}'. Choose from {list(models)}.")
        self.models = models
        self.best_name = best_name
        self.feature_ranges = feature_ranges      # min and max of each feature seen in training

    # ---------------------------------------------------------------- input checks
    def validate_inputs(self, values: dict) -> None:
        """Reject missing, non-numeric or physically impossible values."""
        for name in FEATURES:
            if name not in values:
                raise ValueError(f"Missing value for '{name}'.")
            try:
                number = float(values[name])
            except (TypeError, ValueError):
                raise ValueError(f"{FEATURE_LABELS[name]} must be a number.") from None
            if not np.isfinite(number):
                raise ValueError(f"{FEATURE_LABELS[name]} must be a finite number.")
            low, high = PHYSICAL_LIMITS[name]
            if not low <= number <= high:
                raise ValueError(f"{FEATURE_LABELS[name]} must be between {low} and {high}.")

    def training_range_warnings(self, values: dict) -> list[str]:
        """Warn about values the models never saw in training (their answer is less reliable there)."""
        warnings = []
        for name in FEATURES:
            low, high = self.feature_ranges.loc[name, "min"], self.feature_ranges.loc[name, "max"]
            if not low <= float(values[name]) <= high:
                warnings.append(f"{FEATURE_LABELS[name]} = {values[name]} is outside the range the "
                                f"models learned from ({low:g} to {high:g}), so treat the result with care.")
        return warnings

    # ---------------------------------------------------------------- predictions
    def recommend(self, values: dict, top_k: int = TOP_K, model_name: str | None = None) -> list[Recommendation]:
        """Return the top_k most likely crops, best first."""
        self.validate_inputs(values)
        pipe = self.models[model_name or self.best_name]
        probabilities = pipe.predict_proba(self._to_frame(values))[0]
        # stable sort: if two crops tie, the alphabetical one comes first
        order = np.argsort(-probabilities, kind="stable")[:top_k]
        return [Recommendation(str(pipe.classes_[i]), float(probabilities[i])) for i in order]

    def compare_models(self, values: dict) -> pd.DataFrame:
        """What does each of the three models say for these inputs?"""
        rows = []
        for name in self.models:
            best = self.recommend(values, top_k=1, model_name=name)[0]
            rows.append({"Model": name, "Top choice": best.crop, "Confidence": f"{best.probability:.0%}"})
        return pd.DataFrame(rows)

    @staticmethod
    def _to_frame(values: dict) -> pd.DataFrame:
        # A one-row table with the same column names and order the models were trained on.
        return pd.DataFrame([{name: float(values[name]) for name in FEATURES}], columns=FEATURES)

    # ---------------------------------------------------------------- saving and loading
    def save(self, models_path: Path = MODELS_PATH, info_path: Path = INFO_PATH, extra_info: dict | None = None) -> None:
        models_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"models": self.models, "best_name": self.best_name,
                     "sklearn_version": sklearn.__version__}, models_path)
        info = {"best_model": self.best_name, "trained_on": date.today().isoformat(),
                "scikit_learn_version": sklearn.__version__, **(extra_info or {})}
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")

    @classmethod
    def load_or_train(cls, dataset: CropDataset, models_path: Path = MODELS_PATH,
                      info_path: Path = INFO_PATH) -> "CropRecommender":
        """Load the saved models. If they are missing, or were saved with a different
        scikit-learn version, train fresh ones from the dataset (takes a few seconds)."""
        ranges = dataset.feature_ranges()
        info = json.loads(info_path.read_text(encoding="utf-8")) if Path(info_path).exists() else {}
        try:
            saved = joblib.load(models_path)
            if saved.get("sklearn_version") != sklearn.__version__:
                raise RuntimeError("saved with a different scikit-learn version")
            return cls(saved["models"], info.get("best_model", saved["best_name"]), ranges)
        except Exception:
            models = ModelComparison().fit_final(dataset)
            best = info.get("best_model")
            if best not in models:            # e.g. the saved best was your own tuned version, which is not rebuilt here
                best = "Naive Bayes"
            return cls(models, best, ranges)
