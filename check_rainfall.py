"""Is rainfall on ONE scale? Run:   python check_rainfall.py      (reads data/crop_raw.csv)

The raw file merges two datasets. If one of them measures rainfall differently (for example yearly totals versus
monthly averages), models would learn "which dataset" instead of "which crop needs how much rain". This script shows
whether that is happening and whether a simple conversion is SUPPORTED BY THE DATA. It decides nothing for you.
"""
import pandas as pd

from src.crop_rec.config import RAW_DATA_PATH, TARGET

CUT = 600            # rows above this are treated as "high scale". Look at the histogram, then change it if the gap is elsewhere.
DIVISOR = 12.0       # the conversion being tested: high-scale rows divided by this (yearly total -> monthly average)


def main() -> None:
    d = pd.read_csv(RAW_DATA_PATH)
    d[TARGET] = d[TARGET].astype(str).str.strip().str.lower()

    bins = [-1, 50, 100, 200, 300, 400, 500, 600, 800, 1000, 1500, 2000, 3000, 5000]
    counts = pd.cut(d["rainfall"], bins).value_counts().sort_index()
    print("How many rows have rainfall in each range (mm):")
    print(counts.to_string())
    print(f"\nRows between 300 and {CUT}: {int(d['rainfall'].between(300, CUT).sum())}   "
          f"(a small number here means the two scales are clearly separated)")
    print(f"Rows above {CUT}: {int((d['rainfall'] > CUT).sum())} of {len(d)}")

    d["high"] = d["rainfall"] > CUT
    both = d.groupby(TARGET)["high"].agg(high_rows="sum", all_rows="count")
    both["low_rows"] = both["all_rows"] - both["high_rows"]
    only_low = int(((both["high_rows"] == 0)).sum())
    only_high = int(((both["low_rows"] == 0)).sum())
    shared = both[(both["high_rows"] >= 5) & (both["low_rows"] >= 5)].index
    print(f"\nCrops with only low-scale rows: {only_low}   only high-scale rows: {only_high}   "
          f"in BOTH (at least 5 rows each): {len(shared)}  (of {len(both)} crops)")

    if len(shared) == 0:
        print("\nNo crop appears on both scales, so there is NO evidence in the data for a conversion. "
              "Any divisor would be a guess. Safer choices: keep rainfall as it is and say so, or compare "
              "results with and without the rainfall input.")
        return

    rows = []
    for crop in shared:
        low = d[(d[TARGET] == crop) & ~d["high"]]["rainfall"].median()
        high = d[(d[TARGET] == crop) & d["high"]]["rainfall"].median()
        rows.append((crop, low, high, high / DIVISOR, (high / DIVISOR) / low))
    table = pd.DataFrame(rows, columns=["crop", "median_low", "median_high", f"high/{DIVISOR:g}", "ratio"]).set_index("crop")
    print(f"\nFor crops on both scales: median rainfall of each group, and the high group divided by {DIVISOR:g}")
    print(table.round(1).to_string())
    print(f"\nMedian ratio: {table['ratio'].median():.2f}  (close to 1.0 for most crops = the conversion is supported; "
          "far from 1.0 or all over the place = it is NOT supported)")
    after = d["rainfall"].where(~d["high"], d["rainfall"] / DIVISOR)
    print(f"After the conversion the whole column would range from {after.min():.1f} to {after.max():.1f} mm.")


if __name__ == "__main__":
    main()
