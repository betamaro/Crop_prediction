# START HERE (read this first, then do the steps in order)

## What your teacher's rules mean for the project
1. **At least 5,000 REAL rows**, no synthetic or augmented rows. The augmentation files I sent earlier are dropped.
2. **Cleaned data, work visible.** `cleaning.py` is complete: you must be able to explain every line. `clean_data.py` and `explore_data.py` produce the evidence for your report.
3. **ONE model tested in several versions, with clear results.** The machinery is ready. The model, the versions and the reasons are YOUR choices in `my_experiment.py`. I left them empty on purpose: your teacher does not count parameters chosen by an AI, so if I filled them in they would be worth nothing to you.

## Step 0: tidy your folder (2 min)
Delete: `src/crop_rec/augment.py`, `tests/test_6_augment.py`, `app_v2.py`, `tune_models.py`, `extra_analysis.py`, and the `answer_key/` folder if you still have it (my files, not your work).
Copy everything from this zip over your project folder (replace all). Your own `data.py` stays.

## Step 1: the data (2 min)
`data/crop_raw.csv` = a copy of Kaggle's `merged_crop_dataset.csv`. (`Copy-Item data\merged_crop_dataset.csv data\crop_raw.csv`)

## Step 2: clean it (3 min)
`python clean_data.py`
Read the BEFORE / AFTER table it prints. The result must say 5,000+ rows with no warning. The two settings at the top of `clean_data.py` are your decisions (`DROP_OUTLIERS`, `MIN_ROWS_PER_CROP`): look at the numbers, keep or change them, and write your reason in the README. Do not set them so that fewer than 5,000 rows remain.

## Step 3: look at the data (2 min)
`python explore_data.py`
It prints which inputs matter most and which are correlated, and saves 3 charts. Decide about feature selection and write it in the README (with 7 inputs the usual answer is "kept all, because ...").

## Step 4: check and train (5 min)
`python -m pytest`  (test_8 fails until Step 5; everything else should pass)
`python train.py`   (1-3 minutes: the 3-model table and charts)

## Step 5: YOUR experiment (15-30 min)
Open `my_experiment.py` and fill in the three choices: MODEL_LABEL, at least 6 VERSIONS, and WHY. Read the guide at the top of the file (it explains what each setting does). Then:
`python -m pytest tests/test_8_my_experiment.py`  and  `python my_experiment.py`
It prints the table, picks the best version, confirms it on 5 NEW splits against your default, and puts your winner in the web app. Write down in your own words what the results showed, and whether the winner really beat the default or was inside the noise.

## Step 6: web app + screenshots (10 min)
`python -m streamlit run app.py`. Take 4 screenshots: Recommend (with a result), Crop chart, Model results (shows your versions), About the data (shows your cleaning report). Annotate them in the report.

## Step 7: report (4-5 pages) and README
Fill the README (it has a (fill in) for each part) and write the report from it: cover page, Summary, Technologies, Dataset, ML model, Architecture diagram, 3+ annotated screenshots, Results (versions table mean ± std over 5 runs + charts), GitHub link. Use your own words. Be open about using an AI tutor (README section 6).

## Step 8: GitHub
```
git init
git add .
git commit -m "Crop recommendation system"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPO.git
git push -u origin main
```

## Viva: be ready to explain
What each cleaning check looks for and why the steps are in that order. What each setting you varied does. Why the winner won and how you know it was not luck (the confirmation runs). Why test rows are never used for training. Where the data comes from and what is NOT known about it.
