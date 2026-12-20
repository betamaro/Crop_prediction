"""Clean the raw dataset and save the evidence.   Run:   python clean_data.py

GIVEN glue file. It uses the DataCleaner YOU wrote in src/crop_rec/cleaning.py and produces:
  data/crop_clean.csv                    the cleaned dataset that the rest of the project reads
  reports/metrics/cleaning_report.csv    before / after numbers for your report (Dataset section)

The two settings below are YOUR decisions. Read the report, then decide, and write your reason in the README.
"""
import pandas as pd

from src.crop_rec.cleaning import DataCleaner
from src.crop_rec.config import DATA_PATH, METRICS_DIR, RAW_DATA_PATH

# ---- YOUR DECISIONS ----------------------------------------------------------------------------
DROP_OUTLIERS = False        # True = also remove rows that are unusual for their crop. Real measurements can be
                             # unusual without being wrong, so removing them throws information away.
MIN_ROWS_PER_CROP = 10       # crops with fewer rows than this are removed (too few to learn or test fairly)
RAINFALL_RESCALE_ABOVE = None   # None = leave rainfall alone. A number (for example the gap you saw in
                                # check_rainfall.py) = divide rainfall above it by RAINFALL_DIVISOR.
RAINFALL_DIVISOR = 12.0         # only used when RAINFALL_RESCALE_ABOVE is a number (yearly total -> monthly average)
# ------------------------------------------------------------------------------------------------


def main() -> None:
    if not RAW_DATA_PATH.exists():
        raise SystemExit(f"Put the file you downloaded at {RAW_DATA_PATH} (rename it to crop_raw.csv) and run again.")
    raw = pd.read_csv(RAW_DATA_PATH)
    print(f"Raw file: {raw.shape[0]} rows, {raw.shape[1]} columns")
    print("Columns:", list(raw.columns))

    before_cleaner = DataCleaner(raw)
    before = before_cleaner.report()
    print("\nBEFORE cleaning:")
    print(before.to_string())
    print("\nEmpty cells per column:")
    print(before_cleaner.missing_values().to_string())
    outliers = before_cleaner.outliers_per_crop()
    if len(outliers):
        print("\nRows unusual for their crop (top 10 crops):")
        print(outliers.head(10).to_string())
    print("\nCrops with the fewest rows:")
    print(before_cleaner.crop_counts().head(5).to_string())

    if RAINFALL_RESCALE_ABOVE is not None:
        n = int((raw["rainfall"] > RAINFALL_RESCALE_ABOVE).sum())
        print(f"\nRainfall rescale ON: {n} rows above {RAINFALL_RESCALE_ABOVE} will be divided by {RAINFALL_DIVISOR}")
    cleaned = before_cleaner.clean(drop_outliers=DROP_OUTLIERS, min_rows_per_crop=MIN_ROWS_PER_CROP,
                                   rescale_rainfall_above=RAINFALL_RESCALE_ABOVE,
                                   rainfall_divisor=RAINFALL_DIVISOR)
    after = DataCleaner(cleaned).report()
    comparison = before.join(after, lsuffix="_before", rsuffix="_after")
    print("\nBEFORE vs AFTER:")
    print(comparison.to_string())
    print(f"\nRows removed: {len(raw) - len(cleaned)}   Rows kept: {len(cleaned)}")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(METRICS_DIR / "cleaning_report.csv")
    cleaned.to_csv(DATA_PATH, index=False)
    print(f"\nSaved: {DATA_PATH.name} and reports/metrics/cleaning_report.csv")
    if len(cleaned) < 5000:
        print(f"WARNING: only {len(cleaned)} rows left. Your teacher asked for at least 5,000.")


if __name__ == "__main__":
    main()
