"""YOUR EXPERIMENT checkpoint: python -m pytest tests/test_8_my_experiment.py   (my_experiment.py)"""
from sklearn.pipeline import Pipeline

import my_experiment as mine


def test_one_model_is_chosen():
    assert mine.MODEL_LABEL in mine.MODELS, f"set MODEL_LABEL to one of {list(mine.MODELS)}"


def test_there_are_at_least_six_versions():
    assert len(mine.VERSIONS) >= 6, "write at least 6 versions in VERSIONS"


def test_first_version_is_the_default():
    assert mine.VERSIONS, "write your versions first"
    assert next(iter(mine.VERSIONS.values())) == {}, "the FIRST version must be the plain default: {}"


def test_versions_are_different_from_each_other():
    settings = [repr(sorted(v.items())) for v in mine.VERSIONS.values()]
    assert len(set(settings)) == len(settings), "two versions have exactly the same settings"


def test_every_version_builds_an_untrained_pipeline():
    assert mine.VERSIONS, "write your versions first"
    for name, settings in mine.VERSIONS.items():
        pipe = mine.make_model(**settings)
        assert isinstance(pipe, Pipeline), f"version '{name}' did not build a Pipeline"
        assert len(pipe.steps) == 2
        assert not hasattr(pipe, "classes_"), "the pipeline must be untrained"



