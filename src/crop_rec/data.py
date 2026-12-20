"""STEP 1 - Loading and cleaning the data. This file is your "preprocessing".

Check your work any time with:   python -m pytest tests/test_1_data.py

HOW THIS KIT WORKS
  * Every `raise NotImplementedError(...)` is a blank for YOU to fill in.
    Delete that line and write the real code. The hints above each blank tell you what to do.
  * Stuck for more than 20 minutes on one blank? Look at answer_key/data.py, then close it and
    type the code yourself from memory. Copy-pasting teaches you nothing, and in the viva
    you will be asked to explain every line.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import DATA_PATH, FEATURES, TARGET


class CropDataset:
    """Loads the Crop Recommendation CSV and makes sure it is clean.

    Preprocessing steps (these are the ones you will list in your report):
      1. check that all 8 expected columns exist
      2. check that there are no missing values
      3. check that the 7 feature columns are numbers
      4. tidy the crop names (remove spaces around them, make them lower case)
      5. remove exact duplicate rows (this dataset has none, but real data often does)

    Scaling the numbers is NOT done here. It happens later inside each model's Pipeline, so that
    the scaler only ever learns from training rows. (Be ready to explain why in the viva.)
    """

    # ------------------------------------------------------------ GIVEN (read it, do not change it)
    def __init__(self, path: str | Path = DATA_PATH):
        self.path = Path(path)
        self.df: pd.DataFrame | None = None      # stays None until load() is called

    def _need_df(self) -> pd.DataFrame:
        if self.df is None:
            raise RuntimeError("Call load() first.")
        return self.df


    def load(self) -> "CropDataset":
        if not self.path.exists():
            raise FileNotFoundError(
                f"Dataset not found at {self.path}. Download crop_recommendation.csv "
                "from Kaggle and put it in the 'data' folder.")
        df = pd.read_csv(self.path)
        self._validate(df)
        df[TARGET] = df[TARGET].astype(str).str.strip().str.lower()
        df = df.drop_duplicates().reset_index(drop=True)
        self.df = df
        return self

    # ------------------------------------------------------------ BLANK 2
    @staticmethod
    def _validate(df: pd.DataFrame) -> None:

        needed = FEATURES + [TARGET]
        missing = [name for name in needed if name not in df.columns]
        if missing:
            raise ValueError(f"Dataset is missing column(s): {missing}")
        if df[needed].isna().any().any():
            raise ValueError("Dataset contains missing values. Clean them before training.")
        for name in FEATURES:
            if not pd.api.types.is_numeric_dtype(df[name]):
                raise ValueError(f"Column '{name}' must be numeric.")
        

    # ------------------------------------------------------------ BLANK 3 (three tiny ones)
    @property
    def X(self) -> pd.DataFrame:
                return self._need_df()[FEATURES]

    @property
    def y(self) -> pd.Series:
                return self._need_df()[TARGET]

    @property
    def crops(self) -> list[str]:
                return sorted(self._need_df()[TARGET].unique())
    # ------------------------------------------------------------ BLANK 4
    def feature_ranges(self) -> pd.DataFrame:
       
                return self.X.agg(["min", "max"]).T

   
    def crop_profile(self) -> pd.DataFrame:
                return self._need_df().groupby(TARGET)[FEATURES].mean()

    # ------------------------------------------------------------ BLANK 6
    def summary(self) -> dict:
        df = self._need_df()
        counts = df[TARGET].value_counts()
        return {
            "rows": len(df),
            "features": len(FEATURES),
            "crops": int(df[TARGET].nunique()),
            "rows_per_crop_min": int(counts.min()),
            "rows_per_crop_max": int(counts.max()),
        }