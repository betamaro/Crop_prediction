"""STEP 4 checkpoint: python -m pytest tests/test_4_plots.py   (needs Step 1 finished)"""
import matplotlib
import pytest

matplotlib.use("Agg")

from src.crop_rec import plots
from src.crop_rec.data import CropDataset


@pytest.fixture(scope="module")
def dataset():
    return CropDataset().load()


def figure_texts(fig):
    fig.canvas.draw()                                    # makes matplotlib create the tick labels
    return [t.get_text() for t in fig.findobj(matplotlib.text.Text)]


def test_chart_has_two_panels(dataset):
    fig = plots.rainfall_temperature_chart(dataset.df)
    assert len(fig.axes) >= 2, "you need two side-by-side panels: plt.subplots(1, 2, ...)"


def test_chart_mentions_rainfall_and_temperature(dataset):
    fig = plots.rainfall_temperature_chart(dataset.df)
    labels = " ".join(ax.get_title() + " " + ax.get_xlabel() + " " + ax.get_ylabel() for ax in fig.axes).lower()
    assert "rain" in labels and "temp" in labels, "put 'rainfall' and 'temperature' in the titles or axis labels"


def test_chart_shows_every_crop(dataset):
    fig = plots.rainfall_temperature_chart(dataset.df)
    texts = set(figure_texts(fig))
    missing = [c for c in dataset.crops if c not in texts]
    assert not missing, f"these crops are not on the chart: {missing}"


def test_given_charts_still_work(dataset):
    # These three are provided. If this fails you changed something in them.
    from src.crop_rec.models import ModelComparison
    comparison = ModelComparison(seeds=[0, 1])
    comparison.evaluate(dataset)
    assert plots.model_comparison(comparison.summary()) is not None
    matrix, labels = comparison.confusion_["Naive Bayes"]
    assert plots.confusion_matrix_figure(matrix, labels, "test") is not None
