"""STEP 3 checkpoint: python -m pytest tests/test_3_recommender.py   (needs Steps 1 and 2 finished)"""
import joblib
import pytest

from src.crop_rec.config import PHYSICAL_LIMITS
from src.crop_rec.data import CropDataset
from src.crop_rec.models import ModelComparison
from src.crop_rec.recommender import CropRecommender


@pytest.fixture(scope="module")
def dataset():
    return CropDataset().load()


@pytest.fixture(scope="module")
def recommender(dataset):
    return CropRecommender(ModelComparison().fit_final(dataset), "Naive Bayes", dataset.feature_ranges())


@pytest.fixture()
def typical(dataset):
    """The average conditions of the first crop (alphabetically)."""
    return dataset.crop_profile().iloc[0].to_dict()


def test_top_three_are_sorted_and_valid(recommender, typical):
    recs = recommender.recommend(typical, top_k=3)
    assert len(recs) == 3
    probabilities = [r.probability for r in recs]
    assert probabilities == sorted(probabilities, reverse=True)
    assert 0 <= sum(probabilities) <= 1.0000001
    assert len({r.crop for r in recs}) == 3


def test_typical_conditions_usually_put_that_crop_in_the_top_three(recommender, dataset):
    profile = dataset.crop_profile()
    hits = sum(crop in [r.crop for r in recommender.recommend(profile.loc[crop].to_dict(), top_k=3)]
               for crop in profile.index)
    assert hits >= 0.5 * len(profile), "the typical conditions of a crop should usually rank that crop in the top 3"


def test_compare_models_has_one_row_per_model(recommender, typical):
    table = recommender.compare_models(typical)
    assert list(table["Model"]) == ["Naive Bayes", "kNN", "MLP"]
    assert {"Top choice", "Confidence"} <= set(table.columns)
    assert table["Confidence"].str.endswith("%").all()


def test_missing_value_is_rejected(recommender, typical):
    del typical["ph"]
    with pytest.raises(ValueError, match="Missing"):
        recommender.recommend(typical)


@pytest.mark.parametrize("name,bad", [("ph", 20), ("rainfall", -5), ("humidity", 150), ("temperature", "hot"),
                                      ("N", float("nan"))])
def test_impossible_values_are_rejected(recommender, typical, name, bad):
    typical[name] = bad
    with pytest.raises(ValueError):
        recommender.recommend(typical)


def test_warning_only_when_outside_training_range(recommender, typical):
    assert recommender.training_range_warnings(typical) == []
    outside = recommender.feature_ranges.loc["rainfall", "max"] + 1
    if outside > PHYSICAL_LIMITS["rainfall"][1]:
        pytest.skip("the data already reaches the physical limit for rainfall")
    typical["rainfall"] = outside
    warnings = recommender.training_range_warnings(typical)
    assert len(warnings) == 1 and "Rainfall" in warnings[0]


def test_unknown_model_name_is_rejected(dataset):
    with pytest.raises(ValueError):
        CropRecommender({}, "Nope", dataset.feature_ranges())


def test_save_and_load_round_trip(recommender, dataset, typical, tmp_path):
    models_path, info_path = tmp_path / "m.joblib", tmp_path / "info.json"
    recommender.save(models_path, info_path)
    loaded = CropRecommender.load_or_train(dataset, models_path, info_path)
    assert loaded.best_name == "Naive Bayes"
    assert loaded.recommend(typical)[0].crop == recommender.recommend(typical)[0].crop


def test_missing_model_file_falls_back_to_retraining(dataset, typical, tmp_path):
    loaded = CropRecommender.load_or_train(dataset, tmp_path / "none.joblib", tmp_path / "none.json")
    assert len(loaded.recommend(typical)) == 3


def test_fallback_survives_a_saved_best_name_that_is_not_rebuilt(dataset, typical, tmp_path):
    info = tmp_path / "info.json"
    info.write_text('{"best_model": "My tuned version"}', encoding="utf-8")
    loaded = CropRecommender.load_or_train(dataset, tmp_path / "none.joblib", info)
    assert loaded.best_name in loaded.models
