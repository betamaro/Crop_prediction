# START HERE: Crop Recommendation System (write-it-yourself kit)

You write the code. The tests tell you when each piece is right. Nothing here is hidden magic.

## The rules of the kit

* Every `raise NotImplementedError("TODO ...")` is a **blank for you**. Delete that line, write the code.
  The hints sit right above each blank. Parts marked **GIVEN** are already written: read them, do not change them.
* Work in order: **Step 1 → 2 → 3 → 4 → 5**. Each step has one test file. Run it after every blank.
* A red test is information, not failure. Read the last lines: they say what is wrong.
* Stuck for 20 minutes on one blank? Open the matching file in `answer_key/`, read it, **close it**, then type
  your own version from memory. Pasting it in teaches you nothing, and in the viva each of you must explain every line.

## One-time setup (VS Code terminal, PowerShell)

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Always `python -m pip` and `python -m pytest`, never plain `pip` / `pytest` (your PC blocks `pip.exe`).

## The five steps

| Step | File you edit | What you write | Check it with |
|------|---------------|----------------|---------------|
| 1 | `src/crop_rec/data.py` | load, validate and clean the CSV (the **preprocessing**) | `python -m pytest tests/test_1_data.py` |
| 2 | `src/crop_rec/models.py` | the 3 models, the 5-run grading, mean ± std | `python -m pytest tests/test_2_models.py` |
| 3 | `src/crop_rec/recommender.py` | input checks, top-3 answer, range warnings | `python -m pytest tests/test_3_recommender.py` |
| 4 | `src/crop_rec/plots.py` | the rainfall + temperature chart | `python -m pytest tests/test_4_plots.py` |
| 5 | `app.py` | the Streamlit web page | `python -m pytest tests/test_5_app.py` |

When Steps 1-4 are green, run `python train.py`. It prints your results table and saves the CSVs and charts
for the report (`reports/`). Then finish Step 5 and run the app:

```
python -m streamlit run app.py
```

Run **everything** with `python -m pytest` (all green = project complete).

## Before you submit

* `README.md`: fill in the team table and paste in **your own** results from `python train.py`.
* Delete the `answer_key/` folder from your GitHub repo (it is a study aid, not part of your project).
* Be able to explain every file. If you can't explain a line, ask me, or look it up, before the viva.
