"""STEP 9 checkpoint: python -m pytest tests/test_9_novelty.py   (the app's 'unusual field' warning)"""
import numpy as np
import pandas as pd

from src.crop_rec.config import FEATURES
from src.crop_rec.data import CropDataset
from src.crop_rec.novelty import FieldNoveltyChecker


def test_a_real_row_is_not_unusual():
    X = CropDataset().load().X
    assert not FieldNoveltyChecker(X).is_unusual(X.iloc[0][FEATURES].to_dict())


def test_values_far_outside_the_data_are_unusual():
    X = CropDataset().load().X
    far = {name: float(X[name].max() + 3 * X[name].std()) for name in FEATURES}
    assert FieldNoveltyChecker(X).is_unusual(far)


def test_real_rows_with_a_tiny_change_are_mostly_not_unusual():
    X = CropDataset().load().X[FEATURES]
    rng = np.random.default_rng(0)
    nudged = pd.DataFrame(X.values + rng.normal(0, 0.05 * X.std().values, X.shape), columns=FEATURES)
    assert FieldNoveltyChecker(X).unusual_share(nudged) < 0.3
