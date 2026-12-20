"""STEP 2 checkpoint: python -m pytest tests/test_2_models.py   (needs Step 1 finished)"""
import math

import pytest

from src.crop_rec.data import CropDataset
from src.crop_rec.models import METRIC_COLUMNS, ModelComparison


@pytest.fixture(scope="module")
def dataset():
    return CropDataset().load()


def test_three_models_are_built_in_order():
    models = ModelComparison.build_models()
    assert list(models) == ["Naive Bayes", "kNN", "MLP"]
    for pipe in models.values():
        assert [name for name, _ in pipe.steps] == ["scale", "model"]     # scaler first, then the classifier


def test_evaluation_produces_valid_metrics(dataset):
    comparison = ModelComparison(seeds=[0, 1])
    runs = comparison.evaluate(dataset)
    assert len(runs) == 2 * 3                                      # 2 runs x 3 models
    assert {"run", "seed", "model", "train_seconds", *METRIC_COLUMNS} <= set(runs.columns)
    for column in METRIC_COLUMNS:
        assert runs[column].between(0, 1).all()
    assert sorted(runs["run"].unique()) == [1, 2]


def test_summary_has_mean_and_std_for_each_model(dataset):
    comparison = ModelComparison(seeds=[0, 1, 2])
    comparison.evaluate(dataset)
    summary = comparison.summary()
    assert list(summary.index) == ["Naive Bayes", "kNN", "MLP"]
    assert {"accuracy_mean", "accuracy_std", "f1_mean", "f1_std", "top3_accuracy_mean"} <= set(summary.columns)
    runs = comparison.runs_
    nb = runs[runs["model"] == "Naive Bayes"]["accuracy"]
    assert summary.loc["Naive Bayes", "accuracy_mean"] == pytest.approx(nb.mean())
    assert summary.loc["Naive Bayes", "accuracy_std"] == pytest.approx(nb.std(ddof=1))
    assert comparison.best_model_name() in summary.index


def test_confusion_matrix_is_kept_for_the_first_run(dataset):
    comparison = ModelComparison(seeds=[0, 1])
    comparison.evaluate(dataset)
    matrix, labels = comparison.confusion_["Naive Bayes"]
    n = len(dataset.crops)
    assert matrix.shape == (n, n) and len(labels) == n
    assert matrix.sum() == math.ceil(0.2 * len(dataset.X))          # the 20% hidden test rows


def test_models_beat_random_guessing_by_a_lot(dataset):
    comparison = ModelComparison(seeds=[0])
    comparison.evaluate(dataset)
    random_guess = 1 / len(dataset.crops)
    assert (comparison.summary()["accuracy_mean"] > 5 * random_guess).all()


def test_summary_before_evaluate_is_an_error():
    with pytest.raises(RuntimeError, match="evaluate"):
        ModelComparison().summary()


def test_final_models_are_trained_on_all_rows(dataset):
    models = ModelComparison().fit_final(dataset)
    assert list(models) == ["Naive Bayes", "kNN", "MLP"]
    for pipe in models.values():
        assert len(pipe.classes_) == len(dataset.crops)              # a fitted pipeline knows every crop
