"""STEP A checkpoint: python -m pytest tests/test_6_cleaning.py   (your DataCleaner in src/crop_rec/cleaning.py)"""
import numpy as np
import pandas as pd
import pytest

from src.crop_rec.cleaning import DataCleaner
from src.crop_rec.config import FEATURES, PHYSICAL_LIMITS, TARGET


def table(rows):
    return pd.DataFrame(rows, columns=FEATURES + [TARGET])


GOOD = [50, 40, 30, 25.0, 70.0, 6.5, 100.0]


@pytest.fixture()
def messy():
    rows = [GOOD + ["rice"], GOOD + ["rice"],                      # an exact duplicate
            [60, 41, 31, 26.0, 71.0, 6.4, 110.0, " Rice "],          # same crop, untidy name
            [61, 42, 32, 27.0, 72.0, 6.3, 120.0, "rice"],
            [10, 10, 10, 18.0, 60.0, 7.0, 50.0, "wheat"],
            [11, 11, 11, 19.0, 61.0, 7.1, 51.0, "wheat"],
            [12, 12, 12, 20.0, 62.0, 7.2, 52.0, "wheat"],
            [50, 40, 30, 25.0, 70.0, 20.0, 100.0, "wheat"],          # impossible pH of 20
            [50, 40, 30, np.nan, 70.0, 6.5, 100.0, "wheat"],         # an empty cell
            [90, 90, 90, 30.0, 80.0, 6.0, 90.0, "mango"]]            # a crop with only one row
    return table(rows)


def test_missing_values_counts_per_column(messy):
    counts = DataCleaner(messy).missing_values()
    assert counts["temperature"] == 1 and counts.sum() == 1
    assert set(counts.index) == set(FEATURES + [TARGET])


def test_duplicate_count(messy):
    assert DataCleaner(messy).duplicate_count() == 1
    assert isinstance(DataCleaner(messy).duplicate_count(), int)


def test_out_of_range_count(messy):
    assert DataCleaner(messy).out_of_range_count() == 2             # pH 20, and the empty temperature


def test_crop_counts_are_sorted_smallest_first(messy):
    counts = DataCleaner(messy).crop_counts()
    assert list(counts.values) == sorted(counts.values)
    assert counts.iloc[0] == 1                                       # mango


def test_report_has_the_checks(messy):
    report = DataCleaner(messy).report()
    assert report.loc["rows", "result"] == 10
    assert report.loc["duplicate rows", "result"] == 1


def test_clean_removes_each_problem_in_order(messy):
    cleaned = DataCleaner(messy).clean(min_rows_per_crop=2)
    assert not cleaned.isna().any().any()
    assert set(cleaned[TARGET]) == {"rice", "wheat"}                 # tidy names; mango (1 row) removed
    assert cleaned[TARGET].value_counts()["rice"] == 3               # the duplicate was removed, " Rice " was tidied
    assert cleaned[TARGET].value_counts()["wheat"] == 3
    assert (cleaned["ph"] <= 14).all()                               # the pH 20 row is gone
    assert list(cleaned.index) == list(range(len(cleaned)))          # rows renumbered
    assert len(cleaned) == 6


def test_tidying_happens_before_duplicates_are_looked_for():
    rows = [GOOD + [" RICE"], GOOD + ["rice"], GOOD + ["rice "]] * 5
    assert len(DataCleaner(table(rows)).clean(min_rows_per_crop=1)) == 1


def test_default_min_rows_removes_small_crops(messy):
    assert "mango" not in set(DataCleaner(messy).clean()[TARGET])


def test_outliers_are_only_removed_when_asked():
    rng = np.random.default_rng(0)
    rows = [[50 + rng.normal(), 40 + rng.normal(), 30 + rng.normal(), 25 + rng.normal(), 70 + rng.normal(),
             6.5 + 0.1 * rng.normal(), 100 + rng.normal(), "rice"] for _ in range(60)]
    rows.append([50, 40, 30, 25, 70, 6.5, 280, "rice"])               # rainfall far from the other rice rows
    data = table(rows)
    cleaner = DataCleaner(data)
    assert len(cleaner.clean(min_rows_per_crop=1)) == 61
    assert len(cleaner.clean(drop_outliers=True, min_rows_per_crop=1)) < 61
    assert cleaner.outliers_per_crop().get("rice", 0) >= 1


def test_clean_does_not_change_the_raw_data(messy):
    cleaner = DataCleaner(messy)
    cleaner.clean()
    assert len(cleaner.raw) == 10


def test_missing_column_gives_a_clear_error():
    with pytest.raises(ValueError, match="missing column"):
        DataCleaner(pd.DataFrame({"N": [1]}))


def test_extra_columns_are_dropped():
    data = table([GOOD + ["rice"]] * 12)
    data["Unnamed: 0"] = range(12)
    assert list(DataCleaner(data).raw.columns) == FEATURES + [TARGET]


def test_rainfall_rescale_is_off_by_default_and_works_when_asked():
    limit = PHYSICAL_LIMITS["rainfall"][1]                           # works whatever limit config.py has
    rows = [GOOD[:6] + [100.0 + i, "rice"] for i in range(5)] + [GOOD[:6] + [limit * 12.0, "rice"]]
    cleaner = DataCleaner(table(rows))
    default = cleaner.clean(min_rows_per_crop=1)
    assert len(default) == 5                                         # 12 x the limit is "impossible": removed
    rescaled = cleaner.clean(min_rows_per_crop=1, rescale_rainfall_above=limit, rainfall_divisor=12)
    assert len(rescaled) == 6 and rescaled["rainfall"].max() <= limit  # divided by 12 it fits again
