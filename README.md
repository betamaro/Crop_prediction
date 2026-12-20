# Crop Recommendation System

A machine-learning web app: enter soil and weather values (N, P, K, temperature, humidity, pH, rainfall) and get the best crop plus the top 3 options.

Course project for CIS-315 Introduction to Artificial Intelligence (final project, solo submission).

**Author:** [FILL: full name], roll number [FILL: roll number]

![App screenshot](docs/app_screenshot.png)
<!-- [FILL: create a folder called docs, save one app screenshot there as app_screenshot.png, or delete the line above] -->

## What it does

- Cleans a real crop dataset (6,596 raw rows, 51 crops -> 6,580 rows, 49 crops). No synthetic or augmented rows were added.
- Compares three models (Naive Bayes, kNN, MLP) over 5 runs and reports mean ± standard deviation.
- Tests one model, the MLP, in six versions.
- Tests how stable each model is when the inputs change a little.
- Shows the result in a Streamlit web app with a Matplotlib chart of rainfall and temperature per crop. The app warns when the entered values are unlike any real record.

## Data

- Source: Kaggle "crop dataset" by sashankgarg23: https://www.kaggle.com/datasets/sashankgarg23/crop-dataset
- Licence: [FILL: copy the licence from the Kaggle page]
- The Kaggle page says the file merges two open-source datasets and does not name them. 22 crops have exactly 100 rows and look like the widely used Crop Recommendation dataset, whose own description says it was built by augmenting rainfall, climate and fertiliser data. I added no generated rows, but I cannot prove the source is free of augmentation.
- Raw file: `data/crop_raw.csv` [FILL: write "included in this repository" or "download it from Kaggle and save it here"].
- Columns: N, P, K, temperature, humidity, ph, rainfall (inputs) and label (the crop).
- Sample row: [FILL: copy the first row from the explore_data.py output]

## Cleaning (`python clean_data.py`)

| Step | Result |
|---|---|
| Empty cells, duplicate rows | none found |
| Impossible values | checked against physical limits (`src/crop_rec/config.py`); rainfall limit raised from 600 to 4000 mm after inspecting the data |
| Outliers (1.5 x IQR) | 682 rows flagged and kept (real measurements) |
| Crops with fewer than 10 rows | 2 crops removed |
| Result | 6,580 rows, 49 crops, 11 to 461 rows per crop |

## Models and results

Every model is a scikit-learn pipeline (scaler, then classifier), trained on a stratified 80/20 split (5,264 train / 1,316 test rows), repeated with seeds 0 to 4. Values are mean ± standard deviation over the 5 runs.

| Model | Accuracy | F1 (macro) |
|---|---|---|
| Naive Bayes | 0.9967 ± 0.0017 | 0.9969 ± 0.0019 |
| kNN | 0.9664 ± 0.0041 | 0.9560 ± 0.0041 |
| MLP (64, 32) | 0.9837 ± 0.0037 | 0.9794 ± 0.0047 |

Full tables (with precision and recall) are in `reports/metrics/`, charts in `reports/figures/`.

**MLP in six versions** (`python my_experiment.py`): default, layer of 120, layers (100, 50), alpha 0.001, learning rate 0.002, MinMax scaling. The best version (learning rate 0.002, F1 0.9826 ± 0.0043) was not clearly better than the default on 5 new seeds (+0.0018, smaller than the standard deviation). MinMax scaling was clearly worse (F1 0.9460 ± 0.0092).

**Stability test** (`python robustness_check.py`): random noise added to the inputs.

| Noise (share of each column's std) | Naive Bayes | kNN | MLP |
|---|---|---|---|
| 0% | 0.9967 | 0.9664 | 0.9837 |
| 2.5% | 0.3119 | 0.9658 | 0.9827 |
| 10% | 0.2357 | 0.9571 | 0.9447 |
| 20% | 0.1847 | 0.9155 | 0.8220 |

Naive Bayes scores highest on exact test rows but breaks when the inputs change slightly, so the app starts with kNN. The other models can be chosen in the sidebar.

## Limitations

- Test rows come from the same file as the training rows, so scores overstate accuracy on real fields. The noise test is artificial.
- Rainfall is on different scales in the two source datasets; no clean rescaling was supported by the data (`python rainfall_check.py` shows the scores do not depend on it).
- Crops are unequal in size (11 to 461 rows). I used stratified splits and macro metrics.

## How to run

Python 3.13 was used. In a terminal, from this folder:

```
python -m venv .venv
.venv\Scripts\activate            # Windows (on Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python clean_data.py              # raw -> cleaned data (needs data/crop_raw.csv)
python explore_data.py            # charts about the data
python train.py                   # compares the 3 models and saves artifacts/models.joblib
python my_experiment.py           # MLP in six versions
python robustness_check.py        # stability test
python -m streamlit run app.py    # the web app
python -m pytest                  # automated tests
```

`artifacts/models.joblib` holds the trained models. If it cannot be loaded (for example after a scikit-learn upgrade), run `python train.py` again.

## Project structure

- `app.py`: Streamlit web app
- `src/crop_rec/`: classes and modules (`cleaning.py` DataCleaner, `data.py` CropDataset, `models.py` ModelComparison, `experiments.py` VersionExperiment, `recommender.py` CropRecommender, `novelty.py` FieldNoveltyChecker, `plots.py`, `climate_plot.py`, `config.py`)
- `clean_data.py`, `explore_data.py`, `train.py`, `my_experiment.py`: the pipeline steps
- `robustness_check.py`, `agreement_check.py`, `rainfall_check.py`, `per_crop_report.py`: extra checks
- `tests/`: pytest tests
- `reports/`: metrics (CSV) and charts (PNG)
- `artifacts/`: trained models
- `data/`: raw and cleaned data

## Use of AI tools

This is a solo project. I used Claude for bug fixing and web code: it drafted the project roadmap, recommended the dataset, and wrote the Python code to the errors I reported. The user-interface design was produced by me in Google Stitch and implemented in Streamlit with Claude's help. 
