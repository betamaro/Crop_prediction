"""The web app (Streamlit), styled like the CropCast design.   Run it with:   python -m streamlit run app.py

Streamlit re-runs this whole file from top to bottom every time the user clicks something.
Three tabs: Recommend (the main screen), Model results, About the data.
The answers always come from YOUR trained models (src/crop_rec/recommender.py), never from fixed rules.
"""
import html

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.crop_rec import climate_plot, plots
from src.crop_rec.config import FEATURE_LABELS, FEATURES, FIGURES_DIR, METRICS_DIR, PHYSICAL_LIMITS, TARGET
from src.crop_rec.data import CropDataset
from src.crop_rec.models import METRIC_COLUMNS
from src.crop_rec.novelty import FieldNoveltyChecker
from src.crop_rec.recommender import CropRecommender

st.set_page_config(page_title="CropCast - Crop Recommendation", page_icon="🌱", layout="wide")

# =============================================================== the look (colours and fonts of the design)
STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Commissioner:wght@400;500;600&family=Source+Code+Pro:wght@500;600&display=swap');
html, body, .stApp, [data-testid="stAppViewContainer"], .stApp p, .stApp label, .stApp li, .stApp button
    { font-family: 'Commissioner', sans-serif; }
.stApp, [data-testid="stAppViewContainer"] { background: #EDFDFA; color: #111E1C; }
[data-testid="stHeader"] { background: transparent; }
footer, #MainMenu { visibility: hidden; }
.block-container { max-width: 1280px; padding-top: 1.4rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: #E8F7F4; }

/* cards */
.st-key-topbar { background: #E8F7F4; border-radius: 20px; padding: 14px 24px; }
.st-key-params, .st-key-hero, .st-key-top3, .st-key-chartcard
    { background: #FFFFFF; border-radius: 20px; padding: 24px; }

/* text pieces */
.cc-brand { display: flex; align-items: center; gap: 16px; }
.cc-logo { width: 42px; height: 42px; border-radius: 12px; background: #003A3E; display: flex;
           align-items: center; justify-content: center; font-size: 22px; }
.cc-name { font-family: 'Barlow Condensed', sans-serif; font-weight: 600; font-size: 28px; line-height: 1; color: #111E1C; }
.cc-sub, .cc-muted { font-size: 14px; color: #404849; }
.cc-title { font-family: 'Barlow Condensed', sans-serif; font-weight: 600; font-size: 26px; line-height: 1.15; color: #111E1C; }
.cc-display { font-family: 'Barlow Condensed', sans-serif; font-weight: 700; font-size: 46px; line-height: 1.05;
              letter-spacing: -0.5px; color: #111E1C; margin: 6px 0 2px 0; }
.cc-label { white-space: nowrap; display: flex; justify-content: space-between; font-size: 12px; font-weight: 600; color: #111E1C; margin-bottom: 2px; }
.cc-label span + span { font-family: 'Source Code Pro', monospace; font-weight: 500; color: #404849; }
.cc-hint { font-size: 11px; color: #404849; margin-top: -10px; }
.cc-pill { display: inline-block; border-radius: 9999px; padding: 3px 12px; font-size: 12px; font-weight: 600; margin-right: 8px; }
.cc-amber { background: #FEB63C; color: #6E4900; font-family: 'Source Code Pro', monospace; font-weight: 500; }
.cc-teal { background: #0F5257; color: #FFFFFF; }
.cc-warn { background: #FFDAD6; color: #93000A; }
.cc-tiles { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 14px; }
.cc-tile { background: #E8F7F4; border-radius: 12px; padding: 10px 12px; }
.cc-tile .k { display: block; font-size: 12px; font-weight: 500; color: #404849; }
.cc-tile .v { display: block; font-family: 'Source Code Pro', monospace; font-size: 15px; font-weight: 500; color: #111E1C; }
.cc-card { background: #E8F7F4; border-radius: 16px; padding: 14px 16px; margin-top: 10px; }
.cc-card.focus { background: #E2F1EE; box-shadow: 0 0 0 2px #003A3E; }
.cc-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.cc-rank { display: inline-flex; width: 26px; height: 26px; border-radius: 50%; align-items: center; justify-content: center;
           background: #DCEBE8; font-family: 'Source Code Pro', monospace; font-size: 12px; margin-right: 10px; }
.cc-rank.first { background: #FEB63C; color: #6E4900; }
.cc-cardname { font-weight: 600; font-size: 16px; }
.cc-pct { font-family: 'Source Code Pro', monospace; font-weight: 600; font-size: 15px; color: #003A3E; }
.cc-small { font-size: 13px; color: #404849; }
.cc-note { font-size: 12px; color: #404849; margin-top: 12px; }
.cc-foot { background: #E8F7F4; border-radius: 16px; padding: 10px 14px; display: flex; flex-wrap: wrap;
           justify-content: space-between; gap: 6px 12px; font-size: 13px; font-weight: 600; }
.cc-foot span + span, .cc-foot div + div { font-family: 'Source Code Pro', monospace; font-size: 11px; font-weight: 500; color: #404849; }

/* inputs */
[data-testid="stNumberInput"] div[data-baseweb="input"], [data-testid="stNumberInput"] div[data-baseweb="base-input"]
    { background: #E2F1EE; border: none; border-radius: 12px; }
[data-testid="stNumberInput"] input { font-family: 'Source Code Pro', monospace; font-weight: 500; color: #111E1C; background: transparent; }
[data-testid="stNumberInput"] button { background: #E2F1EE; border: none; color: #404849; }

/* buttons: Predict = dark teal, Reset = light; Reset is shown on the left (like the design) */
.st-key-actions [data-testid="stHorizontalBlock"] { flex-direction: row-reverse; }
[data-testid="stBaseButton-primary"] { background: #003A3E; color: #FFFFFF; border: none; border-radius: 12px; font-weight: 600; }
[data-testid="stBaseButton-primary"]:hover { background: #0F5257; color: #FFFFFF; }
[data-testid="stBaseButton-primary"] p { color: #FFFFFF; }
[data-testid="stBaseButton-secondary"] { background: #DCEBE8; color: #111E1C; border: none; border-radius: 12px; font-weight: 600; }
[data-testid="stBaseButton-secondary"]:hover { background: #D7E6E3; color: #111E1C; }

/* round "chips": sample fields (top bar) and the chart filter */
.st-key-topbar [data-testid="stBaseButton-secondary"], .st-key-chart_mode [data-testid="stBaseButton-secondary"],
.st-key-chart_mode [data-testid="stBaseButton-primary"]
    { border-radius: 9999px; font-size: 12px; font-weight: 500; padding: 2px 10px; min-height: 2rem; }
.st-key-topbar [data-testid="stBaseButton-secondary"] { background: #FFFFFF; }
.st-key-topbar [data-testid="stBaseButton-secondary"]:hover { background: #DCEBE8; }
.st-key-chart_mode [data-testid="stBaseButton-secondary"] { background: #E2F1EE; }

/* tabs */
[data-testid="stTabs"] [data-orientation="horizontal"] { border-bottom: none !important; box-shadow: none !important; }
[role="tablist"] { gap: 8px; border-bottom: none !important; box-shadow: none !important; }
[role="tab"] { background: #E2F1EE !important; border-radius: 9999px !important; padding: 6px 20px !important;
               height: auto !important; }
[role="tab"] p { font-weight: 600; font-size: 14px; color: #111E1C; }
[role="tab"][aria-selected="true"] { background: #003A3E !important; }
[role="tab"][aria-selected="true"] p { color: #FFFFFF !important; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"],
.react-aria-SelectionIndicator { display: none !important; }
[data-testid="stAppDeployButton"] { display: none; }
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)

# =============================================================== what each input looks like
SHORT_NAMES = {"N": "Nitrogen (N)", "P": "Phosphorus (P)", "K": "Potassium (K)", "temperature": "Temperature",
               "humidity": "Humidity", "ph": "Soil pH", "rainfall": "Rainfall"}
UNITS = {"N": "", "P": "", "K": "", "temperature": "°C", "humidity": "%", "ph": "pH", "rainfall": "mm"}
STEPS = {"N": 1.0, "P": 1.0, "K": 1.0, "temperature": 0.1, "humidity": 0.5, "ph": 0.1, "rainfall": 1.0}
DECIMALS = {"N": 0, "P": 0, "K": 0, "temperature": 1, "humidity": 1, "ph": 1, "rainfall": 0}
PREFERRED_SAMPLE_CROPS = ["rice", "maize", "jute", "wheat", "apple", "banana", "chickpea", "coffee", "cotton"]


def pretty(crop: str) -> str:
    return html.escape(crop.replace("_", " ").title())


@st.cache_resource          # load once, reuse on every click
def load_everything():
    dataset = CropDataset().load()
    return dataset, CropRecommender.load_or_train(dataset), FieldNoveltyChecker(dataset.X)


dataset, recommender, novelty = load_everything()
model_names = list(recommender.models)
profile = dataset.crop_profile()                                   # the average of every input, per crop
rows_per_crop = dataset.df[TARGET].value_counts()
ranges = dataset.feature_ranges()


def sample_fields() -> dict:
    """Three ready-made fields = the typical (average) values of three crops in YOUR data."""
    chosen = [c for c in PREFERRED_SAMPLE_CROPS if c in profile.index][:3] or list(profile.index[:3])
    return {f"Typical {c.replace('_', ' ')}": {n: round(float(profile.loc[c, n]), DECIMALS[n]) for n in FEATURES}
            for c in chosen}


SAMPLES = sample_fields()
DEFAULTS = next(iter(SAMPLES.values()))
for feature in FEATURES:
    st.session_state.setdefault(f"in_{feature}", float(DEFAULTS[feature]))
st.session_state.setdefault("submitted", {n: float(v) for n, v in DEFAULTS.items()})


def use_values(values: dict) -> None:
    for feature in FEATURES:
        st.session_state[f"in_{feature}"] = float(values[feature])
    st.session_state["submitted"] = {n: float(values[n]) for n in FEATURES}


def on_reset() -> None:
    use_values(DEFAULTS)


CHART_MODES = ["All crops", "Top 3 only"]
st.session_state.setdefault("chart_mode", CHART_MODES[0])


def set_chart_mode(option: str) -> None:
    st.session_state["chart_mode"] = option


# ---- sidebar: which model gives the answer
def pick_default_model() -> str:
    """Start with the model that stays most accurate when inputs are a little off (made by robustness_check.py);
    without that file, start with the model that scored best on exact test rows."""
    results = METRICS_DIR / "robustness_summary.csv"
    if results.exists():
        table = pd.read_csv(results)
        at_ten_percent = table[table["noise"].round(3).eq(0.10) & table["model"].isin(model_names)]
        if len(at_ten_percent):
            return at_ten_percent.sort_values("accuracy_mean").iloc[-1]["model"]
    return recommender.best_name


default_model = pick_default_model()
chosen_model = st.sidebar.selectbox(
    "Model used for the answer", model_names, index=model_names.index(default_model),
    format_func=lambda m: f"{m} (default)" if m == default_model else m)


def robustness_accuracy(model: str, noise: float) -> float:
    table = pd.read_csv(METRICS_DIR / "robustness_summary.csv")
    return float(table[table["model"].eq(model) & table["noise"].round(3).eq(noise)]["accuracy_mean"].iloc[0])


if default_model == recommender.best_name:
    st.sidebar.caption("All models were trained on the same cleaned data. The default is the best model in testing.")
else:
    st.sidebar.caption(
        f"All models were trained on the same cleaned data. {recommender.best_name} scores highest on exact test rows "
        f"({robustness_accuracy(recommender.best_name, 0.0):.3f}) but only "
        f"{robustness_accuracy(recommender.best_name, 0.10):.3f} when every input is changed by 10% of its spread. "
        f"{default_model} keeps {robustness_accuracy(default_model, 0.10):.3f}, so the app starts with it "
        "(see robustness_check.py).")

# =============================================================== top bar
with st.container(key="topbar"):
    brand, samples = st.columns([5, 6], vertical_alignment="center")
    brand.markdown(
        '<div class="cc-brand"><div class="cc-logo">🌿</div><div><div class="cc-name">CropCast</div>'
        '<div class="cc-sub">Soil &amp; weather crop recommendation advisor</div></div></div>', unsafe_allow_html=True)
    with samples:
        label_col, *chip_columns = st.columns([1.3] + [1.6] * len(SAMPLES), vertical_alignment="center")
        label_col.markdown('<span class="cc-muted" style="white-space:nowrap">Sample fields:</span>', unsafe_allow_html=True)
        for position, (chip_column, (chip_label, chip_values)) in enumerate(zip(chip_columns, SAMPLES.items())):
            chip_column.button(chip_label, key=f"sample_{position}", on_click=use_values, args=(chip_values,),
                               use_container_width=True)

st.write("")
tab_recommend, tab_results, tab_about = st.tabs(["Recommend", "Model results", "About the data"])

# =============================================================== tab 1: recommend
with tab_recommend:
    # ------------------------------------------------ the input card
    with st.container(key="params"):
        head_text, head_actions = st.columns([3, 2], vertical_alignment="center")
        head_text.markdown(
            '<div class="cc-title">Soil &amp; Weather Parameters</div>'
            '<div class="cc-sub">Enter your field measurements to rank the best-suited crops.</div>',
            unsafe_allow_html=True)
        with head_actions:
            with st.container(key="actions"):
                predict_col, reset_col = st.columns(2)
                predict_clicked = predict_col.button("Predict Best Crop", type="primary", use_container_width=True)
                reset_col.button("Reset Defaults", on_click=on_reset, use_container_width=True)

        values = {}
        for column, feature in zip(st.columns(7), FEATURES):
            low, high = PHYSICAL_LIMITS[feature]
            with column:
                st.markdown(f'<div class="cc-label"><span>{SHORT_NAMES[feature]}</span><span>{UNITS[feature]}</span></div>',
                            unsafe_allow_html=True)
                values[feature] = st.number_input(
                    FEATURE_LABELS[feature], min_value=float(low), max_value=float(high), step=STEPS[feature],
                    format=f"%.{DECIMALS[feature]}f", key=f"in_{feature}", label_visibility="collapsed")
                st.markdown(f'<div class="cc-hint">in the data: {ranges.loc[feature, "min"]:.{DECIMALS[feature]}f}–{ranges.loc[feature, "max"]:.{DECIMALS[feature]}f}</div>',
                            unsafe_allow_html=True)

    if predict_clicked:
        st.session_state["submitted"] = dict(values)          # remember what was submitted
    submitted = st.session_state["submitted"]
    if any(abs(values[n] - submitted[n]) > 1e-9 for n in FEATURES):
        st.caption("You changed a value. Press **Predict Best Crop** to update the answer.")

    # ------------------------------------------------ the answer
    try:
        recommendations = recommender.recommend(submitted, model_name=chosen_model)
    except ValueError as problem:
        st.error(str(problem))
    else:
        best = recommendations[0]
        comparison = recommender.compare_models(submitted)           # what each of the 3 models says
        models_agree = comparison["Top choice"].nunique() == 1
        unusual = novelty.is_unusual(submitted)
        for message in recommender.training_range_warnings(submitted):
            st.warning(message)
        if unusual:
            st.warning("This combination of values is unlike any real field in the data (further from the nearest "
                       "real row than 95% of real rows are from theirs). The models have to guess here and may "
                       "disagree, so treat the answer as a guess, not as advice.")

        st.write("")
        left, right = st.columns([5, 7], gap="large")
        with left:
            with st.container(key="hero"):
                typical = profile.loc[best.crop]
                st.markdown(
                    f'<span class="cc-pill cc-amber">#1 Best Match</span>'
                    f'<span class="cc-pill cc-teal">{best.probability:.0%} confident</span>'
                    f'<span class="cc-pill {"cc-teal" if models_agree else "cc-warn"}">'
                    f'{"all 3 models agree" if models_agree else "the 3 models disagree"}</span>'
                    f'<div class="cc-display" data-crop="{html.escape(best.crop)}">{pretty(best.crop)}</div>'
                    f'<div class="cc-small">The {html.escape(chosen_model)} model picks {pretty(best.crop).lower()} for your values. '
                    f'The training data has {int(rows_per_crop[best.crop]):,} {html.escape(best.crop.replace("_", " "))} rows.</div>'
                    f'<div class="cc-tiles">'
                    f'<div class="cc-tile"><span class="k">Typical N / P / K</span>'
                    f'<span class="v">{typical["N"]:.0f} / {typical["P"]:.0f} / {typical["K"]:.0f}</span></div>'
                    f'<div class="cc-tile"><span class="k">Typical soil pH</span><span class="v">{typical["ph"]:.1f} pH</span></div>'
                    f'<div class="cc-tile"><span class="k">Mean temperature</span><span class="v">{typical["temperature"]:.1f} °C</span></div>'
                    f'<div class="cc-tile"><span class="k">Mean rainfall</span><span class="v">{typical["rainfall"]:.0f} mm</span></div>'
                    f'</div>', unsafe_allow_html=True)

            with st.container(key="top3"):
                cards = ""
                for rank, rec in enumerate(recommendations, start=1):
                    crop_means = profile.loc[rec.crop]
                    cards += (
                        f'<div class="cc-card{" focus" if rank == 1 else ""}" data-crop="{html.escape(rec.crop)}">'
                        f'<div class="cc-row"><div><span class="cc-rank{" first" if rank == 1 else ""}">#{rank}</span>'
                        f'<span class="cc-cardname">{pretty(rec.crop)}</span></div>'
                        f'<span class="cc-pct">{rec.probability:.0%}</span></div>'
                        f'<div class="cc-row"><span class="cc-small">Rain {crop_means["rainfall"]:.0f} mm · '
                        f'Temp {crop_means["temperature"]:.1f} °C</span>'
                        f'<span class="cc-small">pH {crop_means["ph"]:.1f}</span></div></div>')
                st.markdown(
                    f'<div class="cc-title">Top 3 Crop Options</div>'
                    f'<div class="cc-sub">The three crops the {html.escape(chosen_model)} model finds most likely.</div>'
                    f'{cards}'
                    f'<div class="cc-note">A high percentage means the model is sure, not that it is right. '
                    f'Naive Bayes in particular is often over-confident.</div>', unsafe_allow_html=True)

        with right:
            with st.container(key="chartcard"):
                st.markdown(
                    '<div class="cc-title">Rainfall &amp; Temperature Across Crops</div>'
                    '<div class="cc-sub">Average rainfall (mm) and temperature (°C) of each crop in the cleaned data.</div>',
                    unsafe_allow_html=True)
                with st.container(key="chart_mode"):
                    filter_columns = st.columns([1, 1, 2.5])
                    for filter_column, option in zip(filter_columns, CHART_MODES):
                        filter_column.button(
                            option, key=f"mode_{option}", on_click=set_chart_mode, args=(option,),
                            type="primary" if st.session_state["chart_mode"] == option else "secondary",
                            use_container_width=True)
                mode = st.session_state["chart_mode"]
                figure = climate_plot.climate_scatter(
                    profile[["rainfall", "temperature"]], submitted, [r.crop for r in recommendations],
                    only_top=(mode == "Top 3 only"))
                st.pyplot(figure)
                plt.close(figure)
                st.markdown(
                    f'<div class="cc-foot"><div>Best: {pretty(best.crop)}</div>'
                    f'<div>Rainfall: {typical["rainfall"]:.0f} mm</div>'
                    f'<div>Temp: {typical["temperature"]:.1f} °C</div>'
                    f'<div>Humidity: {typical["humidity"]:.0f}%</div></div>', unsafe_allow_html=True)

        st.write("")
        with st.expander("Do the other models agree?"):
            st.dataframe(comparison, hide_index=True)
            st.caption("When the models disagree, the field is usually unlike the real fields in the data. "
                       "The yellow warning above says so.")
        with st.expander("Average rainfall, temperature and inputs of every crop"):
            st.pyplot(plots.rainfall_temperature_chart(dataset.df))
            st.write("Average of each input for every crop (from the training data):")
            st.dataframe(profile.round(1))

# =============================================================== tab 2: model results
with tab_results:
    summary_file = METRICS_DIR / "summary_mean_std.csv"
    if not summary_file.exists():
        st.info("Run `python train.py` first to create the results.")
    else:
        summary = pd.read_csv(summary_file, index_col=0)
        table = pd.DataFrame({
            metric.replace("top3_accuracy", "top-3 accuracy").capitalize():
                [f"{summary.loc[m, metric + '_mean']:.4f} ± {summary.loc[m, metric + '_std']:.4f}"
                 for m in summary.index]
            for metric in METRIC_COLUMNS}, index=summary.index)
        table.index.name = "Model"
        st.subheader("Results: mean ± standard deviation over 5 runs")
        st.dataframe(table)
        versions_file = METRICS_DIR / "versions_summary.csv"
        if versions_file.exists():
            versions = pd.read_csv(versions_file, index_col=0)
            st.subheader("My model, tested in several versions")
            st.dataframe(pd.DataFrame({
                "F1": [f"{versions.loc[v, 'f1_mean']:.4f} ± {versions.loc[v, 'f1_std']:.4f}" for v in versions.index],
                "Accuracy": [f"{versions.loc[v, 'accuracy_mean']:.4f} ± {versions.loc[v, 'accuracy_std']:.4f}"
                             for v in versions.index]}, index=versions.index))
        for filename, caption in [
                ("model_comparison.png", "Dots are the mean score, whiskers are the standard deviation."),
                ("confusion_matrix.png", "Rows are the real crop, columns the predicted crop (run 1)."),
                ("model_versions.png", "Versions of the one model I chose to test (my_experiment.py); orange = best.")]:
            if (FIGURES_DIR / filename).exists():
                st.image(str(FIGURES_DIR / filename), caption=caption, width=760)

# =============================================================== tab 3: about the data
with tab_about:
    info = dataset.summary()
    st.write(f"**{info['rows']:,} rows (after cleaning)**, {info['features']} input features, {info['crops']} crops, "
             f"{info['rows_per_crop_min']} to {info['rows_per_crop_max']} rows per crop.")
    cleaning_file = METRICS_DIR / "cleaning_report.csv"
    if cleaning_file.exists():
        st.write("What the cleaning checks found, before and after:")
        st.dataframe(pd.read_csv(cleaning_file, index_col=0))
    st.write("A sample row:")
    st.dataframe(dataset.df.head(1), hide_index=True)
    st.markdown(
        "**Preprocessing:** check the columns, empty cells and numbers; tidy the crop names; remove duplicate "
        "rows; remove impossible values; scale the numbers inside each model's pipeline.\n\n"
        f"**Limits to keep in mind:** the crops are not equally common in the data ({info['rows_per_crop_min']} to "
        f"{info['rows_per_crop_max']} rows each), and the rainfall column mixes values measured on different scales "
        "(the data was merged from two sources). The data does not cover season, irrigation or prices, so a high "
        "test score does not promise the same accuracy on real farms.")
