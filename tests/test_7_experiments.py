"""CHECK of the GIVEN runner (not your choices): python -m pytest tests/test_7_experiments.py"""
import pytest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.crop_rec import experiments
from src.crop_rec.data import CropDataset
from src.crop_rec.models import METRIC_COLUMNS


def toy_make_model(**settings):                      # only used to test the runner, not a suggestion
    return Pipeline([("scale", StandardScaler()), ("model", KNeighborsClassifier(**settings))])


TOY_VERSIONS = {"first": {}, "second": {"n_neighbors": 3}, "third": {"n_neighbors": 9}}


@pytest.fixture(scope="module")
def dataset():
    return CropDataset().load()


@pytest.fixture(scope="module")
def experiment(dataset):
    exp = experiments.VersionExperiment(toy_make_model, TOY_VERSIONS, dataset, seeds=[0, 1, 2])
    exp.run()
    return exp


def test_every_version_is_graded_on_every_run(experiment):
    runs = experiment.runs_
    assert len(runs) == 3 * 3
    assert set(runs["version"]) == set(TOY_VERSIONS)
    for column in METRIC_COLUMNS:
        assert runs[column].between(0, 1).all()


def test_all_versions_see_the_same_splits(experiment):
    runs = experiment.runs_
    assert runs.groupby("version")["seed"].apply(tuple).nunique() == 1


def test_summary_keeps_the_order_and_has_mean_and_std(experiment):
    summary = experiment.summary()
    assert list(summary.index) == list(TOY_VERSIONS)
    assert {"f1_mean", "f1_std", "accuracy_mean", "accuracy_std", "train_seconds_mean"} <= set(summary.columns)
    first = experiment.runs_[experiment.runs_["version"] == "first"]["f1"]
    assert summary.loc["first", "f1_mean"] == pytest.approx(first.mean())
    assert summary.loc["first", "f1_std"] == pytest.approx(first.std(ddof=1))


def test_best_version_has_the_highest_mean_f1(experiment):
    summary = experiment.summary()
    assert summary.loc[experiment.best_version(), "f1_mean"] == summary["f1_mean"].max()


def test_confirmation_uses_new_splits(experiment):
    confirm = experiment.confirm("second", "first")
    assert list(confirm.index) == ["first", "second"]
    assert set(experiment.confirm_runs_["seed"]) == set(experiments.CONFIRM_SEEDS)
    assert not set(experiments.CONFIRM_SEEDS) & set(experiment.seeds)


def test_confirming_the_baseline_against_itself_has_one_row(experiment):
    assert list(experiment.confirm("first", "first").index) == ["first"]


def test_summary_before_run_is_an_error(dataset):
    with pytest.raises(RuntimeError, match="run"):
        experiments.VersionExperiment(toy_make_model, TOY_VERSIONS, dataset).summary()


def test_empty_versions_are_rejected(dataset):
    with pytest.raises(ValueError, match="my_experiment"):
        experiments.VersionExperiment(toy_make_model, {}, dataset)


def test_chart_is_made(experiment):
    fig = experiments.versions_chart(experiment.summary(), experiment.best_version(), "toy")
    assert fig is not None


def test_chosen_version_can_be_added_to_the_app(experiment, dataset, tmp_path):
    pipe = experiment.fit_version("second")
    recommender = experiments.add_to_app(dataset, "My toy: second", pipe,
                                         models_path=tmp_path / "m.joblib", info_path=tmp_path / "i.json")
    assert recommender.best_name == "My toy: second"
    assert {"Naive Bayes", "kNN", "MLP", "My toy: second"} <= set(recommender.models)
    typical = dataset.crop_profile().iloc[0].to_dict()
    assert len(recommender.recommend(typical)) == 3
