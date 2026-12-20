"""STEP A: check the raw dataset for problems, clean it, and keep the evidence.

This file is COMPLETE. Read every line before your viva: you must be able to say what each check
looks for and why the cleaning steps are in this order. The checks run on the raw file you downloaded,
print a report (it goes into your project report), and produce data/crop_clean.csv, the file every other
part of the project reads.
"""
from __future__ import annotations

import pandas as pd

from .config import FEATURES, PHYSICAL_LIMITS, TARGET


class DataCleaner:
    """Looks for problems in the raw table and removes the ones you decide to remove."""

    def __init__(self, df: pd.DataFrame):
        missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
        if missing:
            raise ValueError(f"The dataset is missing column(s): {missing}. Check the column names "
                             "(config.py has the names the project expects).")
        # keep only the 8 columns we use (drops index columns and other extras) and work on a copy
        self.raw = df[FEATURES + [TARGET]].copy()

    # ------------------------------------------------------------------ the checks
    def missing_values(self) -> pd.Series:
        """Check 1: how many EMPTY cells does each column have? (.isna() marks them, .sum() counts per column)"""
        return self.raw.isna().sum()

    def duplicate_count(self) -> int:
        """Check 2: how many rows are an exact copy of an EARLIER row? (.duplicated() marks every repeat)"""
        return int(self.raw.duplicated().sum())

    def out_of_range_count(self) -> int:
        """Check 3: how many rows contain an impossible value (for example pH 20, or negative rainfall)?
        The limits are PHYSICAL_LIMITS in config.py."""
        return int(self._out_of_range_mask(self.raw).sum())

    def crop_counts(self) -> pd.Series:
        """Check 4: how many rows does each crop have, smallest first? Crops with very few rows
        cannot be learned or tested fairly."""
        return self.raw[TARGET].value_counts().sort_values()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _out_of_range_mask(df: pd.DataFrame) -> pd.Series:
        """True for each row where ANY feature is outside the physical limits in config.py."""
        bad = pd.Series(False, index=df.index)
        for name in FEATURES:
            low, high = PHYSICAL_LIMITS[name]
            bad |= ~df[name].between(low, high)          # NaN also counts as "not in range"
        return bad

    @staticmethod
    def _outlier_mask(df: pd.DataFrame) -> pd.Series:
        """True for each row that is unusual FOR ITS OWN CROP on any feature.

        "Unusual" = outside 1.5 x IQR of that crop's values (the same rule a box plot uses for its dots).
        We compare a row with other rows of the SAME crop, because a rainfall that is normal for rice
        would be an outlier among chickpeas."""
        flagged = pd.Series(False, index=df.index)
        for name in FEATURES:
            q1 = df.groupby(TARGET)[name].transform(lambda s: s.quantile(0.25))
            q3 = df.groupby(TARGET)[name].transform(lambda s: s.quantile(0.75))
            iqr = q3 - q1
            flagged |= (df[name] < q1 - 1.5 * iqr) | (df[name] > q3 + 1.5 * iqr)
        return flagged

    def outliers_per_crop(self) -> pd.Series:
        """How many unusual rows each crop has (only crops with at least one)."""
        tidy = self.raw.dropna().copy()
        tidy[TARGET] = tidy[TARGET].astype(str).str.strip().str.lower()
        counts = self._outlier_mask(tidy).groupby(tidy[TARGET]).sum()
        return counts[counts > 0].sort_values(ascending=False)

    def report(self) -> pd.DataFrame:
        """One table with every check."""
        tidy = self.raw.dropna().copy()
        tidy[TARGET] = tidy[TARGET].astype(str).str.strip().str.lower()
        counts = self.crop_counts()
        rows = [
            ("rows", len(self.raw)),
            ("crops", int(self.raw[TARGET].nunique())),
            ("empty cells (all columns)", int(self.missing_values().sum())),
            ("duplicate rows", self.duplicate_count()),
            ("rows with impossible values", self.out_of_range_count()),
            ("rows unusual for their crop (1.5 x IQR rule)", int(self._outlier_mask(tidy).sum())),
            ("fewest rows for one crop", int(counts.iloc[0])),
            ("most rows for one crop", int(counts.iloc[-1])),
        ]
        return pd.DataFrame(rows, columns=["check", "result"]).set_index("check")

    # ------------------------------------------------------------------ the cleaning
    def clean(self, drop_outliers: bool = False, min_rows_per_crop: int = 10,
              rescale_rainfall_above: float | None = None, rainfall_divisor: float = 12.0) -> pd.DataFrame:
        """Return the cleaned table. The steps, IN THIS ORDER, on a copy of the raw data:

          1. drop every row that has an empty cell
          2. tidy the crop names: remove spaces, make lower case
          3. drop exact duplicate rows
          4. OPTIONAL, only if rescale_rainfall_above is a number: rows whose rainfall is ABOVE that number are
             divided by rainfall_divisor (use it only if check_rainfall.py gives evidence that those rows use a
             different rainfall scale, for example yearly totals mixed with monthly averages)
          5. drop rows with impossible values
          6. only if drop_outliers is True: drop the rows that are unusual for their crop
          7. drop every crop that has fewer than min_rows_per_crop rows
          8. renumber the rows 0, 1, 2 ... and return the table

        Why this order: names are tidied BEFORE looking for duplicates (so " Rice" and "rice" match), empty
        cells are dropped BEFORE tidying (otherwise an empty name becomes the text "nan"), and the rainfall
        rescale comes BEFORE the impossible-value check (otherwise yearly totals would be thrown away as "impossible").
        """
        table = self.raw.copy()
        table = table.dropna()                                                          # 1
        table[TARGET] = table[TARGET].astype(str).str.strip().str.lower()               # 2
        table = table.drop_duplicates()                                                 # 3
        if rescale_rainfall_above is not None:                                          # 4
            high = table["rainfall"] > rescale_rainfall_above
            table.loc[high, "rainfall"] = table.loc[high, "rainfall"] / rainfall_divisor
        table = table[~self._out_of_range_mask(table)]                                  # 5
        if drop_outliers:                                                               # 6
            table = table[~self._outlier_mask(table)]
        counts = table[TARGET].value_counts()                                           # 7
        table = table[table[TARGET].isin(counts[counts >= min_rows_per_crop].index)]
        return table.reset_index(drop=True)                                             # 8
