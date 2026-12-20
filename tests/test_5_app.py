"""STEP 5 checkpoint: python -m pytest tests/test_5_app.py   (needs Steps 1-4 finished)

The test finds each of your 7 inputs by its LABEL (use FEATURE_LABELS[name] as the label), fills them with
the typical conditions of one crop, clicks the Predict button, and looks for one of the recommended crops on the page.
"""
from pathlib import Path

import pytest

from src.crop_rec.config import FEATURE_LABELS, FEATURES
from src.crop_rec.data import CropDataset
from src.crop_rec.recommender import CropRecommender

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
ROOT = Path(__file__).resolve().parents[1]


def run_app():
    return streamlit_testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()


def page_text(at):
    parts = []
    for group in (at.markdown, at.success, at.info, at.warning, at.error, at.caption, at.subheader,
                  at.header, at.title, at.text, at.metric, at.dataframe, at.table):
        for element in group:
            parts.append(str(getattr(element, "value", "")))
    return " ".join(parts).lower()


def test_app_starts_without_errors():
    at = run_app()
    assert not at.exception, at.exception
    assert len(at.number_input) == 7, "expected 7 st.number_input boxes (one per feature)"
    assert len(at.button) >= 1, "expected a button (st.button)"


def inputs_by_label(at):
    boxes = {n.label: n for n in at.number_input}
    missing = [FEATURE_LABELS[name] for name in FEATURES if FEATURE_LABELS[name] not in boxes]
    assert not missing, f"use FEATURE_LABELS[name] as the label of each number_input. Not found: {missing}"
    return boxes


def test_every_feature_has_a_labelled_input():
    inputs_by_label(run_app())


def predict_button(at):
    """The button that asks for the recommendation: the first button whose label says predict/recommend/best,
    otherwise simply the first button (so your own app can use its own label)."""
    for button in at.button:
        if any(word in button.label.lower() for word in ("predict", "recommend", "best")):
            return button
    return at.button[0]


def test_app_names_a_recommended_crop():
    dataset = CropDataset().load()
    typical = dataset.crop_profile().iloc[0]
    expected = [r.crop for r in CropRecommender.load_or_train(dataset).recommend(typical.to_dict())]
    at = run_app()
    boxes = inputs_by_label(at)
    for name in FEATURES:
        boxes[FEATURE_LABELS[name]].set_value(float(typical[name]))
    at.run()
    predict_button(at).click().run()
    assert not at.exception, at.exception
    text = page_text(at)
    assert any(crop in text for crop in expected), "after the click the page should say which crop is best"


def test_app_shows_the_rainfall_temperature_chart():
    at = run_app()
    assert not at.exception, at.exception
    assert len(at.get("image")) + len(at.get("imgs")) >= 1, "TODO 6: show the chart with st.pyplot(plots.rainfall_temperature_chart(dataset.df))"
