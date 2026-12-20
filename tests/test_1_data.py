"""STEP 1 checkpoint: python -m pytest tests/test_1_data.py"""
import pandas as pd
import pytest

from src.crop_rec.config import FEATURES, TARGET
from src.crop_rec.data import CropDataset


def write_csv(tmp_path, rows, columns=None):
    path = tmp_path / "crops.csv"
    pd.DataFrame(rows, columns=columns or FEATURES + [TARGET]).to_csv(path, index=False)
    return path


def test_dataset_has_at_least_5000_rows():
    info = CropDataset().load().summary()
    assert info["rows"] >= 5000, "your teacher asked for at least 5,000 REAL rows"
    assert info["features"] == 7 and info["crops"] >= 2
    assert info["rows_per_crop_min"] >= 2


def test_x_and_y_and_crops():
    ds = CropDataset().load()
    info = ds.summary()
    assert list(ds.X.columns) == FEATURES and len(ds.X) == info["rows"]
    assert len(ds.y) == info["rows"]
    assert len(ds.crops) == info["crops"] and ds.crops == sorted(ds.crops)


def test_feature_ranges_and_crop_profile():
    ds = CropDataset().load()
    ranges = ds.feature_ranges()
    assert list(ranges.index) == FEATURES and list(ranges.columns) == ["min", "max"]
    assert (ranges["min"] <= ranges["max"]).all()
    profile = ds.crop_profile()
    assert profile.shape == (len(ds.crops), 7)
    assert list(profile.index) == ds.crops and list(profile.columns) == FEATURES
    assert ranges.loc["ph", "min"] >= 0 and ranges.loc["ph", "max"] <= 14


def test_missing_file_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Kaggle"):
        CropDataset(tmp_path / "nope.csv").load()


def test_missing_column_is_rejected(tmp_path):
    path = write_csv(tmp_path, [[1, 2, 3, 4, 5, 6, "rice"]], columns=FEATURES[:-1] + [TARGET])
    with pytest.raises(ValueError, match="missing column"):
        CropDataset(path).load()


def test_missing_values_are_rejected(tmp_path):
    path = write_csv(tmp_path, [[1, 2, 3, 4, 5, 6, None, "rice"]])
    with pytest.raises(ValueError, match="missing values"):
        CropDataset(path).load()


def test_non_numeric_feature_is_rejected(tmp_path):
    path = write_csv(tmp_path, [[1, 2, 3, "hot", 5, 6, 7, "rice"]])
    with pytest.raises(ValueError, match="numeric"):
        CropDataset(path).load()


def test_crop_names_are_tidied_and_duplicates_removed(tmp_path):
    row = [1, 2, 3, 4, 5, 6, 7]
    path = write_csv(tmp_path, [row + [" Rice "], row + ["rice"]])
    ds = CropDataset(path).load()
    assert list(ds.y) == ["rice"]          # tidied, and the duplicate row was dropped
    assert list(ds.df.index) == [0]        # and the rows were renumbered


def test_using_data_before_load_is_an_error():
    with pytest.raises(RuntimeError, match="load"):
        CropDataset().X
