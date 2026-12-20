"""Settings shared by every module: file paths, column names and run settings.

Keeping them in one place means no other file has a path or column name typed in.
"""
from pathlib import Path

# ------------------------------------------------------------------ paths
ROOT = Path(__file__).resolve().parents[2]          # the project folder
RAW_DATA_PATH = ROOT / "data" / "crop_raw.csv"          # the file you downloaded, never edited
DATA_PATH = ROOT / "data" / "crop_clean.csv"            # made by clean_data.py; every other file reads THIS one
ARTIFACT_DIR = ROOT / "artifacts"
MODELS_PATH = ARTIFACT_DIR / "models.joblib"         # the trained models
INFO_PATH = ARTIFACT_DIR / "model_info.json"         # which model is best, when trained, etc.
METRICS_DIR = ROOT / "reports" / "metrics"
FIGURES_DIR = ROOT / "reports" / "figures"

# ------------------------------------------------------------------ dataset columns
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

# Text shown next to each input in the web app. The Kaggle page describes N, P and K
# only as "ratio of ... content in soil", so we do not invent a unit for them.
FEATURE_LABELS = {
    "N": "Nitrogen content in soil (N)",
    "P": "Phosphorus content in soil (P)",
    "K": "Potassium content in soil (K)",
    "temperature": "Temperature (degrees C)",
    "humidity": "Relative humidity (%)",
    "ph": "Soil pH",
    "rainfall": "Rainfall (mm)",
}

# Sanity limits for typed input: values outside these are impossible or absurd,
# so the app rejects them. (Different from the *training range*, which only triggers a warning.)
PHYSICAL_LIMITS = {
    "N": (0, 300),
    "P": (0, 300),
    "K": (0, 300),
    "temperature": (-10, 60),
    "humidity": (0, 100),
    "ph": (0, 14),
    "rainfall": (0, 4000),
}

# ------------------------------------------------------------------ evaluation settings
RUN_SEEDS = [0, 1, 2, 3, 4]      # 5 runs, each with a different random train/test split
TEST_SIZE = 0.2                  # 80% of rows train the model, 20% are hidden and used for grading
TOP_K = 3                        # the app shows the best crop plus the top 3 options
