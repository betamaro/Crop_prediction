"""ANSWER KEY for src/crop_rec/cleaning.py: try it yourself first, then compare. Type it, don't paste it.

Only the 5 TODO methods are shown. Everything else in the file stays as given."""
import pandas as pd

from src.crop_rec.config import TARGET


class DataCleaner:
    def missing_values(self) -> pd.Series:
        return self.raw.isna().sum()

    def duplicate_count(self) -> int:
        return int(self.raw.duplicated().sum())

    def out_of_range_count(self) -> int:
        return int(self._out_of_range_mask(self.raw).sum())

    def crop_counts(self) -> pd.Series:
        return self.raw[TARGET].value_counts().sort_values()

    def clean(self, drop_outliers: bool = False, min_rows_per_crop: int = 10) -> pd.DataFrame:
        table = self.raw.copy()
        table = table.dropna()                                              # 1
        table[TARGET] = table[TARGET].astype(str).str.strip().str.lower()   # 2
        table = table.drop_duplicates()                                     # 3
        table = table[~self._out_of_range_mask(table)]                      # 4
        if drop_outliers:                                                   # 5
            table = table[~self._outlier_mask(table)]
        counts = table[TARGET].value_counts()                               # 6
        table = table[table[TARGET].isin(counts[counts >= min_rows_per_crop].index)]
        return table.reset_index(drop=True)                                 # 7
