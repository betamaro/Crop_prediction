# Crop Recommendation System

A machine-learning web app: enter soil and weather values and get the best crop plus the top 3 options.
Course project: CIS-315 Introduction to AI.

**Team:** (fill in)

| Name | Roll no. | Part |
|---|---|---|
| | | |
| | | |

## 1. The data
- Source: Kaggle "crop dataset" by Sashank Garg: https://www.kaggle.com/datasets/sashankgarg23/crop-dataset
- Licence: (write what the Kaggle page says)
- What the page says about its origin: it merges two open-source agricultural datasets and does not name them. (Add anything you found out.) Some rows are identical to the widely used Crop Recommendation dataset.
- Raw file: 6,596 rows, 8 columns. Inputs: N, P, K (soil), temperature, humidity, ph, rainfall. Target: label (crop, 51 crops).
- Sample row: (copy it from `reports/metrics/sample_row.csv`)
- No synthetic rows were added.

## 2. Cleaning (`src/crop_rec/cleaning.py`, run with `python clean_data.py`)
Checks: empty cells, duplicate rows, impossible values (limits in `config.py`), rows unusual for their crop (1.5 x IQR), rows per crop.
Result: (copy the before/after table from `reports/metrics/cleaning_report.csv`)
My decisions and reasons: (`DROP_OUTLIERS` = ..., because ...;  `MIN_ROWS_PER_CROP` = ..., because ...)
Exploration (`python explore_data.py`): class balance, correlations, feature ranking. Feature selection decision: (kept all 7 features because ... / dropped ... because ...)

## 3. Model and versions (`my_experiment.py`)
Model studied: (name)
Versions tested and why: (your own words, from `WHY` in `my_experiment.py`)
Results over 5 runs, mean ± std (`reports/metrics/versions_summary.csv`): (paste the table)
Confirmation on 5 new splits (`reports/metrics/versions_confirmation.csv`): (paste the table, say whether the gain is real or inside the noise)
Also compared: Naive Bayes, kNN and MLP with default settings (`reports/metrics/summary_mean_std.csv`).

## 4. How to run
```
pip install -r requirements.txt
python clean_data.py        # raw -> cleaned data (put the downloaded file at data/crop_raw.csv first)
python explore_data.py      # charts about the data
python train.py             # 3-model comparison + final models
python my_experiment.py     # my model in several versions; the winner goes into the app
python -m streamlit run app.py
python -m pytest            # tests
```

## 5. Project structure
`src/crop_rec/` classes (cleaning, data, models, experiments, recommender, plots) · `app.py` web app · `tests/` · `reports/` results and charts · `data/` datasets

## 6. Use of AI tools
(Edit this so it is TRUE. Example: An AI assistant was used as a tutor and for code scaffolding (cleaning and testing code, charts). I chose the model and its versions, ran the experiments, and wrote the analysis myself, and I can explain all the code.)
